using System;
using System.Globalization;
using System.Runtime.CompilerServices;

namespace Catalyst.Models
{
    /// <summary>
    /// Splits Japanese into words with TinySegmenter's linear model: a boundary goes before a character when the
    /// weights of the three characters either side of it, of their types, and of the last three decisions add up
    /// to more than zero.
    ///
    /// The model has 42 feature templates, each a dictionary lookup in the original. Here every template over
    /// types and decisions is summed ahead of time into four tables, the single-character ones sit in one row per
    /// character, and each pair and triple of characters is looked up once and its weights kept for the positions
    /// that follow, which leaves about a dozen array reads per character.
    /// </summary>
    internal static partial class JapaneseSegmenter
    {
        // The type of a character: number kanji, kanji, hiragana, katakana, Latin letter, digit, other.
        private const string TYPES = "MHIKANO";
        private const int    T     = 7;
        private const int    OTHER = 6;

        // A past decision: before the text, a boundary, or not one.
        private const string DECISIONS = "UBO";
        private const int    D         = 3;
        private const int    BOUNDARY  = 1, INSIDE = 2;

        private const int ID_BITS = 10;

        private struct Weights
        {
            public int   Key; // the ids of the characters, or 0 for a free slot
            public short W1, W2, W3, W4;
        }

        // The id of each character the model knows (0 for the rest) above the 3 bits of its type.
        private static readonly ushort[]  _classes;
        private static readonly short[]   _unigrams;                                  // 8 per id: UW1 to UW6
        private static readonly Weights[] _bigrams  = new Weights[1024];              // BW1 to BW3
        private static readonly Weights[] _trigrams = new Weights[256];               // TW1 to TW4
        private static readonly int[]     _left     = new int[T * T * T * D * D * D]; // everything over c1 c2 c3 and the decisions
        private static readonly int[]     _middle   = new int[T * T * T * D * D];     // the rest over c2 c3 c4 and the last two decisions
        private static readonly int[]     _right    = new int[T * T * T];             // the rest over c3 c4 c5
        private static readonly int[]     _last     = new int[T * T * T];             // the rest over c4 c5 c6

        private static readonly ushort _beforeText, _afterText1, _afterText2;

        /// <summary>
        /// Splits <paramref name="run"/>, writing the exclusive end of each word to <paramref name="ends"/>, which
        /// has to be as long as the run, and returns how many there are.
        /// </summary>
        public static int Segment(ReadOnlySpan<char> run, Span<int> ends)
        {
            int n     = run.Length;
            int count = 0;

            // k1 to k6 are the characters around the candidate boundary, which is between k3 and k4.
            int k1 = OTHER, k2 = OTHER, k3 = _beforeText, k4 = ClassAt(run, 0), k5 = ClassAt(run, 1), k6 = ClassAt(run, 2);
            int p1 = 0, p2 = 0, p3 = 0;

            Weights pair23, pair34 = Pair(k3, k4), pair45 = Pair(k4, k5);
            Weights triple123, triple234 = default, triple345 = Triple(k3, k4, k5), triple456 = Triple(k4, k5, k6);

            for (int i = 1; i < n; i++)
            {
                k1 = k2; k2 = k3; k3 = k4; k4 = k5; k5 = k6; k6 = ClassAt(run, i + 2);

                pair23    = pair34;    pair34    = pair45;    pair45    = Pair(k4, k5);
                triple123 = triple234; triple234 = triple345; triple345 = triple456; triple456 = Triple(k4, k5, k6);

                int c1 = k1 & 7, c2 = k2 & 7, c3 = k3 & 7, c4 = k4 & 7, c5 = k5 & 7, c6 = k6 & 7;

                int score = _left[((((c1 * T + c2) * T + c3) * D + p1) * D + p2) * D + p3]
                          + _middle[(((c2 * T + c3) * T + c4) * D + p2) * D + p3]
                          + _right[(c3 * T + c4) * T + c5]
                          + _last[(c4 * T + c5) * T + c6]
                          + _unigrams[k1 & ~7] + _unigrams[(k2 & ~7) + 1] + _unigrams[(k3 & ~7) + 2]
                          + _unigrams[(k4 & ~7) + 3] + _unigrams[(k5 & ~7) + 4] + _unigrams[(k6 & ~7) + 5]
                          + pair23.W1 + pair34.W2 + pair45.W3
                          + triple123.W1 + triple234.W2 + triple345.W3 + triple456.W4;

                p1 = p2; p2 = p3; p3 = INSIDE;

                if (score > 0)
                {
                    p3 = BOUNDARY;
                    if (UnspacedScripts.CanBreakAt(run, i)) { ends[count++] = i; }
                }
            }

            ends[count++] = n;
            return count;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int ClassAt(ReadOnlySpan<char> run, int index)
        {
            if ((uint)index < (uint)run.Length) { return _classes[run[index]]; }
            return index == run.Length ? _afterText1 : index == run.Length + 1 ? _afterText2 : OTHER;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Weights Pair(int a, int b)
        {
            a >>= 3; b >>= 3;
            return a == 0 || b == 0 ? default : Find(_bigrams, (a << ID_BITS) | b);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Weights Triple(int a, int b, int c)
        {
            a >>= 3; b >>= 3; c >>= 3;
            return a == 0 || b == 0 || c == 0 ? default : Find(_trigrams, (((a << ID_BITS) | b) << ID_BITS) | c);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Weights Find(Weights[] table, int key)
        {
            int slot = Slot(table, key);
            while (true)
            {
                ref var entry = ref table[slot];
                if (entry.Key == key) { return entry; }
                if (entry.Key == 0)   { return default; }
                slot = (slot + 1) & (table.Length - 1);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int Slot(Weights[] table, int key) => (int)(((uint)key * 2654435769u) >> 16) & (table.Length - 1);

        static JapaneseSegmenter()
        {
            _classes = new ushort[0x10000];
            Array.Fill(_classes, (ushort)OTHER);
            Range('一', '龠', 'H');
            foreach (var c in "一二三四五六七八九十百千万億兆") { Range(c, c, 'M'); }
            foreach (var c in "々〆ヵヶ")                       { Range(c, c, 'H'); }
            Range('ぁ', 'ん', 'I');
            Range('ァ', 'ヴ', 'K');
            foreach (var c in "ーｰ\uFF9E")                      { Range(c, c, 'K'); }
            Range('ｱ', 'ﾝ', 'K');
            Range('a', 'z', 'A'); Range('A', 'Z', 'A'); Range('ａ', 'ｚ', 'A'); Range('Ａ', 'Ｚ', 'A');
            Range('0', '9', 'N'); Range('０', '９', 'N');

            _unigrams = new short[8 << ID_BITS];
            int ids   = 0;

            _beforeText = (ushort)((++ids << 3) | OTHER);
            _afterText1 = (ushort)((++ids << 3) | OTHER);
            _afterText2 = (ushort)((++ids << 3) | OTHER);

            int template = 0;
            foreach (var weights in new[] { UW1, UW2, UW3, UW4, UW5, UW6 })
            {
                foreach (var (key, weight) in Parse(weights)) { _unigrams[(Ids(key, ref ids)[0] << 3) + template] = weight; }
                template++;
            }

            template = 0;
            foreach (var weights in new[] { BW1, BW2, BW3 })
            {
                foreach (var (key, weight) in Parse(weights))
                {
                    var id = Ids(key, ref ids);
                    Store(_bigrams, (id[0] << ID_BITS) | id[1], template, weight);
                }
                template++;
            }

            template = 0;
            foreach (var weights in new[] { TW1, TW2, TW3, TW4 })
            {
                foreach (var (key, weight) in Parse(weights))
                {
                    var id = Ids(key, ref ids);
                    Store(_trigrams, (((id[0] << ID_BITS) | id[1]) << ID_BITS) | id[2], template, weight);
                }
                template++;
            }

            // What each template reads, in the order of its key's letters: decisions p1 to p3, types c1 to c6.
            Sum(_left, "c1c2c3p1p2p3", (UP1, "p1"), (UP2, "p2"), (UP3, "p3"), (BP1, "p1p2"), (BP2, "p2p3"),
                                       (UC1, "c1"), (UC2, "c2"), (UC3, "c3"), (BC1, "c2c3"), (TC1, "c1c2c3"),
                                       (UQ1, "p1c1"), (UQ2, "p2c2"), (UQ3, "p3c3"), (BQ1, "p2c2c3"), (BQ3, "p3c2c3"),
                                       (TQ1, "p2c1c2c3"), (TQ3, "p3c1c2c3"));
            Sum(_middle, "c2c3c4p2p3", (UC4, "c4"), (BC2, "c3c4"), (TC2, "c2c3c4"),
                                       (BQ2, "p2c3c4"), (BQ4, "p3c3c4"), (TQ2, "p2c2c3c4"), (TQ4, "p3c2c3c4"));
            Sum(_right, "c3c4c5",      (UC5, "c5"), (BC3, "c4c5"), (TC3, "c3c4c5"));
            Sum(_last,  "c4c5c6",      (UC6, "c6"), (TC4, "c4c5c6"));

            for (int i = 0; i < _left.Length; i++) { _left[i] += BIAS; }
        }

        private static void Range(char first, char last, char type)
        {
            for (int c = first; c <= last; c++) { _classes[c] = (ushort)TYPES.IndexOf(type); }
        }

        // The ids of the characters of a key, giving one to those not seen before.
        private static int[] Ids(string key, ref int ids)
        {
            if (key == "E1") { return new[] { _afterText1 >> 3 }; }
            if (key == "E2") { return new[] { _afterText2 >> 3 }; }

            bool atStart = key.StartsWith("B1", StringComparison.Ordinal);
            var  result  = new int[atStart ? key.Length - 1 : key.Length];

            for (int i = 0; i < result.Length; i++)
            {
                if (i == 0 && atStart) { result[i] = _beforeText >> 3; continue; }

                ref ushort known = ref _classes[key[atStart ? i + 1 : i]];
                if (known >> 3 == 0) { known |= (ushort)(++ids << 3); }
                result[i] = known >> 3;
            }
            return result;
        }

        private static void Store(Weights[] table, int key, int template, short weight)
        {
            int slot = Slot(table, key);
            while (table[slot].Key != 0 && table[slot].Key != key) { slot = (slot + 1) & (table.Length - 1); }

            ref var entry = ref table[slot];
            entry.Key = key;
            switch (template)
            {
                case 0: entry.W1 = weight; break;
                case 1: entry.W2 = weight; break;
                case 2: entry.W3 = weight; break;
                case 3: entry.W4 = weight; break;
            }
        }

        // Adds each template's weights to every cell of the table whose coordinates match the feature.
        private static void Sum(int[] table, string axes, params (string weights, string reads)[] templates)
        {
            int  dimensions = axes.Length / 2;
            var  at         = new int[dimensions];
            var  key        = new char[dimensions];

            foreach (var (weights, reads) in templates)
            {
                var features = Parse(weights);

                for (int cell = 0; cell < table.Length; cell++)
                {
                    for (int d = dimensions - 1, rest = cell; d >= 0; d--)
                    {
                        int size = axes[2 * d] == 'c' ? T : D;
                        at[d] = rest % size;
                        rest /= size;
                    }

                    int length = reads.Length / 2;
                    for (int r = 0; r < length; r++)
                    {
                        int d  = axes.IndexOf(reads.Substring(2 * r, 2), StringComparison.Ordinal) / 2;
                        key[r] = (reads[2 * r] == 'c' ? TYPES : DECISIONS)[at[d]];
                    }

                    foreach (var (feature, weight) in features)
                    {
                        if (feature.AsSpan().SequenceEqual(key.AsSpan(0, length))) { table[cell] += weight; break; }
                    }
                }
            }
        }

        private static (string key, short weight)[] Parse(string weights)
        {
            return Array.ConvertAll(weights.Split(' '), pair =>
            {
                int equals = pair.LastIndexOf('=');
                return (pair.Substring(0, equals), short.Parse(pair.AsSpan(equals + 1), NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture));
            });
        }
    }
}
