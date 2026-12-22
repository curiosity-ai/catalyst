using System;
using Mosaik.Core;

namespace Catalyst.Models
{
    /// <summary>
    /// Splits a run of text in a script that does not separate its words. Each dictionary is loaded the first time
    /// text needs it, so a process that never sees Thai never holds the Thai one.
    /// </summary>
    internal static class WordSegmenter
    {
        private static readonly Lazy<WordDictionary> _chinese = Dictionary("chinese");
        private static readonly Lazy<WordDictionary> _thai    = Dictionary("thai");
        private static readonly Lazy<WordDictionary> _lao     = Dictionary("lao");
        private static readonly Lazy<WordDictionary> _khmer   = Dictionary("khmer");
        private static readonly Lazy<WordDictionary> _burmese = Dictionary("burmese");

        private static Lazy<WordDictionary> Dictionary(string name) => new(() =>
        {
            using var stream = ResourceLoader.OpenResource(typeof(WordSegmenter).Assembly, $"Segmentation.{name}.dict");
            return WordDictionary.Read(stream);
        });

        /// <summary>
        /// Splits <paramref name="run"/>, writing the exclusive end of each word to <paramref name="ends"/>, which
        /// has to be as long as the run, and returns how many there are.
        /// </summary>
        public static int Segment(ReadOnlySpan<char> run, UnspacedScript script, Language language, Span<int> ends)
        {
            if (run.Length == 1) { ends[0] = 1; return 1; }

            switch (script)
            {
                case UnspacedScript.HanKana:
                {
                    // Kana only ever means Japanese; without it, Han is Chinese unless the document says otherwise.
                    if (language == Language.Japanese || HasKana(run)) { return JapaneseSegmenter.Segment(run, ends); }

                    // Korean separates its words, so the few Han characters in it are one already.
                    if (language == Language.Korean) { ends[0] = run.Length; return 1; }

                    return _chinese.Value.Segment(run, ends);
                }
                case UnspacedScript.Thai:    return _thai.Value.Segment(run, ends);
                case UnspacedScript.Lao:     return _lao.Value.Segment(run, ends);
                case UnspacedScript.Khmer:   return _khmer.Value.Segment(run, ends);
                case UnspacedScript.Myanmar: return _burmese.Value.Segment(run, ends);
                default: throw new ArgumentOutOfRangeException(nameof(script));
            }
        }

        private static bool HasKana(ReadOnlySpan<char> run)
        {
            foreach (var c in run)
            {
                if (UnspacedScripts.IsKana(c)) { return true; }
            }
            return false;
        }
    }
}
