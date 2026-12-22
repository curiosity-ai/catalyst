using Catalyst.Models;
using Mosaik.Core;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;

namespace Catalyst.Training
{
    /// <summary>
    /// Trains the model that tells which spaces end a sentence in Thai (Catalyst/Resources/Segmentation/thai.sentences).
    ///
    /// Learns from the UD Thai TUD treebank, whose sentences are joined with a space, and from paragraphs that a large
    /// neural model labelled: *.jsonl files with one [text, [score of each space in it]] per line, written by
    /// Catalyst.Training/scripts/label_thai_sentences.py.
    /// </summary>
    internal static class TrainThaiSentences
    {
        private const int   EPOCHS                = 4;
        private const int   MIN_COUNT             = 10;
        private const int   GOLD_REPEATS          = 4;
        private const int   SENTENCES_PER_TEXT    = 10;
        private const float LEARNING_RATE         = 0.2f;
        private const float TEACHER_THRESHOLD     = -1.1f; // the log-odds from which the neural model calls it a sentence end

        private sealed class Space { public int[] Features; public float Target; }

        internal static void Run(string labelledDirectory, string udThaiTud, string outputDirectory)
        {
            var rng      = new Random(1);
            var examples = new List<Space>();

            foreach (var line in Directory.GetFiles(labelledDirectory, "*.jsonl").Order(StringComparer.Ordinal).SelectMany(File.ReadLines))
            {
                using var json = JsonDocument.Parse(line);
                var text   = json.RootElement[0].GetString();
                var scores = json.RootElement[1].EnumerateArray().Select(v => v.GetSingle()).ToArray();
                var spaces = Enumerable.Range(0, text.Length).Where(i => text[i] == ' ').Zip(scores).ToDictionary(v => v.First, v => Sigmoid(v.Second - TEACHER_THRESHOLD));
                AddExamples(text, spaces, examples);
            }

            int fromTeacher = examples.Count;

            for (int i = 0; i < GOLD_REPEATS; i++)
            {
                foreach (var (text, spaces) in Join(ReadSentences(udThaiTud, "train").OrderBy(_ => rng.Next()).ToList())) { AddExamples(text, spaces, examples); }
            }

            Console.WriteLine($"{fromTeacher} labelled spaces, {examples.Count - fromTeacher} from the treebank");

            // What is only seen a few times says little about other texts.
            var seen = new int[ThaiSentences.BUCKETS];
            foreach (var f in examples.SelectMany(e => e.Features)) { seen[f]++; }
            foreach (var example in examples) { example.Features = Array.FindAll(example.Features, f => seen[f] >= MIN_COUNT); }

            float bias = 0f, biasGradient = 0f;
            var weights   = new float[ThaiSentences.BUCKETS];
            var gradients = new float[ThaiSentences.BUCKETS];

            for (int epoch = 0; epoch < EPOCHS; epoch++)
            {
                rng.Shuffle(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(examples));

                foreach (var example in examples)
                {
                    float error = Sigmoid(bias + example.Features.Sum(f => weights[f])) - example.Target;
                    if (Math.Abs(error) < 0.01f) { continue; }

                    biasGradient += error * error;
                    bias         -= LEARNING_RATE * error / MathF.Sqrt(biasGradient + 1e-6f);

                    foreach (var f in example.Features)
                    {
                        gradients[f] += error * error;
                        weights[f]   -= LEARNING_RATE * error / MathF.Sqrt(gradients[f] + 1e-6f);
                    }
                }
            }

            // One signed byte per bucket; the few weights past the 99.99th percentile are clipped.
            float limit     = weights.Select(Math.Abs).Order().ElementAt((int)(weights.Length * 0.9999));
            var   quantized = Array.ConvertAll(weights, w => (sbyte)Math.Clamp(MathF.Round(w / limit * 127), -127, 127));

            // The bias moves the threshold to where it does best on the development set.
            var dev = new List<Space>();
            foreach (var (text, spaces) in Join(ReadSentences(udThaiTud, "dev"))) { AddExamples(text, spaces, dev); }

            int learned = (int)MathF.Round(bias / limit * 127);
            int best    = Enumerable.Range(learned - 400, 801).MaxBy(b => F1(dev, quantized, b));
            Console.WriteLine($"bias {best} (learned {learned}), F1 on the development set {F1(dev, quantized, best):0.000}");

            Directory.CreateDirectory(outputDirectory);
            using var output = new BinaryWriter(File.Create(Path.Combine(outputDirectory, "thai.sentences")));
            output.Write(best);
            output.Write(Array.ConvertAll(quantized, w => (byte)w));
        }

        private static float Sigmoid(float v) => 1f / (1f + MathF.Exp(-v));

        private static double F1(List<Space> spaces, sbyte[] weights, int bias)
        {
            int correct = 0, predicted = 0, expected = 0;
            foreach (var space in spaces)
            {
                bool isEnd = bias + space.Features.Sum(f => weights[f]) > 0;
                if (isEnd) { predicted++; }
                if (space.Target > 0.5f) { expected++; if (isEnd) { correct++; } }
            }
            return 2.0 * correct / (predicted + expected);
        }

        private static List<string> ReadSentences(string udThaiTud, string split)
        {
            const string TEXT = "# text =";
            return File.ReadLines(Path.Combine(udThaiTud, $"th_tud-ud-{split}.conllu")).Where(l => l.StartsWith(TEXT, StringComparison.Ordinal)).Select(l => l.Substring(TEXT.Length).Trim()).ToList();
        }

        private static IEnumerable<(string text, Dictionary<int, float> spaces)> Join(List<string> sentences)
        {
            foreach (var chunk in sentences.Chunk(SENTENCES_PER_TEXT))
            {
                var text   = string.Join(" ", chunk);
                var spaces = Enumerable.Range(0, text.Length).Where(i => text[i] == ' ').ToDictionary(i => i, _ => 0f);
                int at     = -1;
                foreach (var sentence in chunk.SkipLast(1)) { at += sentence.Length + 1; spaces[at] = 1f; }
                yield return (text, spaces);
            }
        }

        private static void AddExamples(string text, Dictionary<int, float> spaces, List<Space> examples)
        {
            var document = new Document(text, Language.Thai);
            new FastTokenizer(Language.Thai).Parse(document);
            var tokens = document.SelectMany(s => s.Tokens).ToList();
            var begins = tokens.Select(t => t.Begin).ToArray();
            var ends   = tokens.Select(t => t.End).ToArray();

            Span<int> features = stackalloc int[ThaiSentences.MAX_FEATURES];
            int chunkBegin = 0;

            for (int i = 0; i + 1 < begins.Length; i++)
            {
                if (begins[i + 1] <= ends[i] + 1) { continue; }
                if (spaces.TryGetValue(ends[i] + 1, out var target))
                {
                    int count = ThaiSentences.GetFeatures(text, begins, ends, chunkBegin, i, features);
                    examples.Add(new Space { Features = features.Slice(0, count).ToArray(), Target = target });
                }
                chunkBegin = i + 1;
            }
        }
    }
}
