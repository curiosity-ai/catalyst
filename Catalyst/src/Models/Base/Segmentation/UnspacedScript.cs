using System;
using System.Globalization;
using System.Runtime.CompilerServices;

namespace Catalyst.Models
{
    /// <summary>The writing systems that put no space between words, so whitespace says nothing about where one ends.</summary>
    internal enum UnspacedScript : byte
    {
        None,
        HanKana,
        Thai,
        Lao,
        Khmer,
        Myanmar,
        /// <summary>U+200B: Thai, Lao, Khmer and Burmese text uses it to mark a word boundary explicitly.</summary>
        ZeroWidthSpace
    }

    internal static class UnspacedScripts
    {
        /// <summary>Everything below this char is of no interest, which is all of the Latin, Cyrillic, Arabic and Hebrew blocks.</summary>
        private const char FIRST = '\u0E01';
        private const char LAST  = '\uFF9F';

        /// <summary>
        /// The unspaced script <paramref name="c"/> belongs to. Digits and punctuation of these scripts are not
        /// part of them: the tokenizer already knows how to cut those.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static UnspacedScript Of(char c) => c < FIRST ? UnspacedScript.None : OfNonLatin(c);

        private static UnspacedScript OfNonLatin(char c)
        {
            if (c >= 0xAC00 && c <= 0xD7FF) { return UnspacedScript.None; }                          // Hangul, which does use spaces

            if (c >= 0x3400 && c <= 0x9FFF) { return c <= 0x4DBF || c >= 0x4E00 ? UnspacedScript.HanKana : UnspacedScript.None; }

            if (c >= 0x3005 && c <= 0x31FF)
            {
                return c <= 0x3007                                                                    // 々〆〇
                    || (c >= 0x3021 && c <= 0x302F) || (c >= 0x3031 && c <= 0x3035) || (c >= 0x3038 && c <= 0x303C)
                    || (c >= 0x3041 && c <= 0x3096) || (c >= 0x3099 && c <= 0x309A) || (c >= 0x309D && c <= 0x309F)
                    || (c >= 0x30A1 && c <= 0x30FA) || (c >= 0x30FC && c <= 0x30FF) || c >= 0x31F0
                    ? UnspacedScript.HanKana : UnspacedScript.None;
            }

            if (c <= 0x0E4E) { return c <= 0x0E3A || c >= 0x0E40 ? UnspacedScript.Thai : UnspacedScript.None; }
            if (c <= 0x0EFF) { return (c >= 0x0E81 && c <= 0x0ECE) || c >= 0x0EDC ? UnspacedScript.Lao : UnspacedScript.None; }
            if (c >= 0x1000 && c <= 0x109F) { return c <= 0x103F || (c >= 0x1050 && c <= 0x108F) || (c >= 0x109A && c <= 0x109D) ? UnspacedScript.Myanmar : UnspacedScript.None; }
            if (c >= 0x1780 && c <= 0x17DD) { return c <= 0x17D3 || c == 0x17D7 || c >= 0x17DC ? UnspacedScript.Khmer : UnspacedScript.None; }
            if (c == 0x200B) { return UnspacedScript.ZeroWidthSpace; }
            if (c >= 0xAA60 && c <= 0xAA7F) { return UnspacedScript.Myanmar; }
            if (c >= 0xD840 && c <= 0xD8BF) { return UnspacedScript.HanKana; }                       // high surrogates of planes 2 and 3
            if (c >= 0xF900 && c <= 0xFAFF) { return UnspacedScript.HanKana; }
            if (c >= 0xFF66 && c <= 0xFF9F) { return UnspacedScript.HanKana; }                       // halfwidth katakana

            return UnspacedScript.None;
        }

        /// <summary>Hiragana or katakana, full or half width.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static bool IsKana(char c) => (c >= 0x3041 && c <= 0x30FF) || (c >= 0xFF66 && c <= 0xFF9F) || (c >= 0x31F0 && c <= 0x31FF);

        /// <summary>
        /// The index of the first char of <paramref name="text"/> in an unspaced script, or -1. This runs over every
        /// text that gets tokenized, so it is a vectorized range check first; only a char past it, which in other
        /// languages is a curly quote or a dash here and there, is looked at closely.
        /// </summary>
        public static int IndexOf(ReadOnlySpan<char> text)
        {
            int at = 0;
            while (true)
            {
                int next = text.Slice(at).IndexOfAnyInRange(FIRST, LAST);
                if (next < 0) { return -1; }

                // Chars past it come together - a word of Hangul, a quote and a dash - so it pays to look at the
                // following ones too before going back to the vectorized search.
                at += next;
                while (at < text.Length && text[at] >= FIRST)
                {
                    if (OfNonLatin(text[at]) != UnspacedScript.None) { return at; }
                    at++;
                }
            }
        }

        /// <summary>
        /// How many chars from the start of <paramref name="text"/> stay in <paramref name="script"/>, joiners,
        /// variation selectors and the low half of a surrogate pair included.
        /// </summary>
        public static int RunLength(ReadOnlySpan<char> text, UnspacedScript script)
        {
            int i = 0;
            while (i < text.Length)
            {
                char c = text[i];
                bool canExtend = i > 0 && script != UnspacedScript.ZeroWidthSpace;

                if (Of(c) == script)
                {
                    i += char.IsHighSurrogate(c) && i + 1 < text.Length && char.IsLowSurrogate(text[i + 1]) ? 2 : 1;
                }
                else if (canExtend && (c == 0x200C || c == 0x200D || (c >= 0xFE00 && c <= 0xFE0F)))
                {
                    i++;
                }
                else if (canExtend && c == 0xDB40 && i + 1 < text.Length && char.IsLowSurrogate(text[i + 1])) // ideographic variation selectors
                {
                    i += 2;
                }
                else
                {
                    break;
                }
            }
            return i;
        }

        /// <summary>
        /// Whether a word may end right before <paramref name="index"/>: never inside a surrogate pair, before a
        /// combining mark, or between a stacking sign and the consonant it stacks.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static bool CanBreakAt(ReadOnlySpan<char> run, int index)
        {
            char c = run[index];
            if (c >= 0x3400 && c <= 0x9FFF) { return run[index - 1] != 0x200D; }

            char previous = run[index - 1];
            if (previous == 0x17D2 || previous == 0x1039 || previous == 0x200D) { return false; }    // Khmer coeng, Myanmar virama, ZWJ
            if (char.IsLowSurrogate(c) || c == 0xDB40 || c == 0x200C || c == 0x200D) { return false; }

            var category = CharUnicodeInfo.GetUnicodeCategory(c);
            return category != UnicodeCategory.NonSpacingMark && category != UnicodeCategory.SpacingCombiningMark;
        }
    }
}
