using Catalyst.Models;
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;

namespace Catalyst.Training
{
    /// <summary>
    /// Compiles ICU's word lists (icu4c/source/data/brkitr/dictionaries in https://github.com/unicode-org/icu) into
    /// the dictionaries under Catalyst/Resources/Segmentation. The ones in the repository come from release-77-1.
    /// </summary>
    internal static class PrepareWordDictionaries
    {
        // The lists other than ICU's Chinese one carry no frequencies, so all of their words cost the same.
        private const byte UNIFORM_COST = 50;

        internal static void Run(string icuDictionaries, string outputDirectory)
        {
            Directory.CreateDirectory(outputDirectory);

            Compile("cjdict.txt",      "chinese.dict", UnspacedScript.HanKana, joinUnknown: false);
            Compile("thaidict.txt",    "thai.dict",    UnspacedScript.Thai,    joinUnknown: true);
            Compile("laodict.txt",     "lao.dict",     UnspacedScript.Lao,     joinUnknown: true);
            Compile("khmerdict.txt",   "khmer.dict",   UnspacedScript.Khmer,   joinUnknown: true);
            Compile("burmesedict.txt", "burmese.dict", UnspacedScript.Myanmar, joinUnknown: true);

            void Compile(string source, string target, UnspacedScript script, bool joinUnknown)
            {
                var words = new Dictionary<string, byte>(StringComparer.Ordinal);

                foreach (var raw in File.ReadLines(Path.Combine(icuDictionaries, source)))
                {
                    var line = raw.Trim('\uFEFF', ' ', '\t');
                    if (line.Length == 0 || line[0] == '#') { continue; }

                    var columns = line.Split('\t');
                    var word    = columns[0].Trim();

                    // A run handed to the segmenter only holds chars of its script, and one with kana goes to the Japanese segmenter.
                    if (UnspacedScripts.RunLength(word, script) != word.Length || word.Any(UnspacedScripts.IsKana)) { continue; }

                    words[word] = columns.Length > 1 ? byte.Parse(columns[1], CultureInfo.InvariantCulture) : UNIFORM_COST;
                }

                var output = Path.Combine(outputDirectory, target);
                using (var stream = File.Create(output)) { WordDictionary.Write(stream, words, joinUnknown); }
                Console.WriteLine($"{target}: {words.Count} words, {new FileInfo(output).Length} bytes");
            }
        }
    }
}
