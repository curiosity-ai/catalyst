using System;
using System.IO;
using Mosaik.Core;

namespace Catalyst.Models
{
    /// <summary>
    /// Decides which spaces in a Thai text end a sentence. Thai marks that end with nothing but a space, and also
    /// puts spaces between clauses, around numbers and in lists, so only the words around one can tell.
    ///
    /// A linear model over hashed features, small enough to embed: one signed byte per bucket. It learned from the
    /// Thai Universal Dependency Treebank and from Wikipedia text labelled by a much larger neural model; see
    /// TrainThaiSentences in Catalyst.Training, which computes its features with the code below.
    /// </summary>
    internal static class ThaiSentences
    {
        internal const int BUCKETS      = 1 << 17;
        internal const int MAX_FEATURES = 40;

        private static readonly Lazy<(int bias, sbyte[] weights)> _model = new(() =>
        {
            using var stream = ResourceLoader.OpenResource(typeof(ThaiSentences).Assembly, "Segmentation.thai.sentences");
            using var reader = new BinaryReader(stream);
            int bias = reader.ReadInt32();
            return (bias, (sbyte[])(object)reader.ReadBytes(BUCKETS));
        });

        /// <summary>Whether there is anything in <paramref name="text"/> for <see cref="FindEnds"/> to look at.</summary>
        public static bool HasThai(ReadOnlySpan<char> text) => text.IndexOfAnyInRange('\u0E01', '\u0E4E') >= 0;

        /// <summary>
        /// Sets <paramref name="isEnd"/> for the tokens that a sentence ends with. The tokens are given by where they
        /// begin and end (inclusive) in <paramref name="text"/>. Outside of a Thai document only the spaces between
        /// two Thai words are considered.
        /// </summary>
        public static void FindEnds(ReadOnlySpan<char> text, ReadOnlySpan<int> begins, ReadOnlySpan<int> ends, bool isThaiDocument, Span<bool> isEnd)
        {
            var (bias, weights) = _model.Value;
            Span<int> features = stackalloc int[MAX_FEATURES];

            int chunkBegin = 0; // the first token of the stretch without spaces that ends with token i

            for (int i = 0; i + 1 < begins.Length; i++)
            {
                if (begins[i + 1] <= ends[i] + 1) { continue; }

                bool thaiBefore = IsThai(text[ends[i]]), thaiAfter = IsThai(text[begins[i + 1]]);

                if (isThaiDocument ? (thaiBefore || thaiAfter) : (thaiBefore && thaiAfter))
                {
                    int count = GetFeatures(text, begins, ends, chunkBegin, i, features);
                    int score = bias;
                    foreach (var feature in features.Slice(0, count)) { score += weights[feature]; }
                    if (score > 0) { isEnd[i] = true; }
                }

                chunkBegin = i + 1;
            }
        }

        private static bool IsThai(char c) => UnspacedScripts.Of(c) == UnspacedScript.Thai;

        /// <summary>The buckets of the features of the space after token <paramref name="i"/>. Returns how many there are.</summary>
        internal static int GetFeatures(ReadOnlySpan<char> text, ReadOnlySpan<int> begins, ReadOnlySpan<int> ends, int chunkBegin, int i, Span<int> features)
        {
            int n = begins.Length, count = 0;

            // The stretch after the space only matters up to where its length no longer makes a difference.
            int nextEnd = i + 1;
            while (nextEnd + 1 < n && begins[nextEnd + 1] == ends[nextEnd] + 1 && ends[nextEnd] - begins[i + 1] < 60) { nextEnd++; }

            var left  = text.Slice(begins[chunkBegin], ends[i] - begins[chunkBegin] + 1);
            var right = text.Slice(begins[i + 1], ends[nextEnd] - begins[i + 1] + 1);

            uint l1 = Word(text, begins, ends, i);
            uint r1 = Word(text, begins, ends, i + 1);

            // A space counts as a word of its own, so these know when the stretch is shorter than they are.
            const uint SPACE = 0x20u, NOTHING = 0u;
            uint l2 = i     > chunkBegin     ? Word(text, begins, ends, i - 1) : SPACE;
            uint l3 = i - 1 > chunkBegin     ? Word(text, begins, ends, i - 2) : i - 1 == chunkBegin ? SPACE : chunkBegin > 0 ? Word(text, begins, ends, chunkBegin - 1) : NOTHING;
            uint r2 = i + 1 < nextEnd        ? Word(text, begins, ends, i + 2) : SPACE;
            uint r3 = i + 2 < nextEnd        ? Word(text, begins, ends, i + 3) : i + 2 == nextEnd ? SPACE : nextEnd + 1 < n ? Word(text, begins, ends, nextEnd + 1) : NOTHING;

            uint leftLength  = (uint)Math.Min(left.Length  / 6, 9);
            uint rightLength = (uint)Math.Min(right.Length / 6, 9);

            features[count++] = Bucket(2, l1);
            features[count++] = Bucket(3, Mix(l1, l2));
            features[count++] = Bucket(4, Mix(Mix(l1, l2), l3));
            features[count++] = Bucket(5, r1);
            features[count++] = Bucket(6, Mix(r1, r2));
            features[count++] = Bucket(7, Mix(Mix(r1, r2), r3));
            features[count++] = Bucket(8, Mix(l1, r1));
            features[count++] = Bucket(9, leftLength);
            features[count++] = Bucket(10, rightLength);
            features[count++] = Bucket(11, leftLength * 10 + rightLength);

            uint hash = 0;
            for (int k = 1; k <= 4 && k <= left.Length; k++)  { hash = Mix(hash, left[left.Length - k]); features[count++] = Bucket((uint)(11 + k), hash); }
            hash = 0;
            for (int k = 1; k <= 4 && k <= right.Length; k++) { hash = Mix(hash, right[k - 1]);          features[count++] = Bucket((uint)(15 + k), hash); }

            for (int k = chunkBegin; k < chunkBegin + 2 && k <= i; k++) { features[count++] = Bucket(20, Word(text, begins, ends, k)); }
            for (int k = i + 2; k < i + 5 && k <= nextEnd; k++)         { features[count++] = Bucket(21, Word(text, begins, ends, k)); }

            features[count++] = Bucket(22, Kind(left[left.Length - 1]) * 8 + Kind(right[0]));

            return count;
        }

        private static uint Kind(char c) => IsThai(c) ? 0u : char.IsDigit(c) ? 1u : c < 128 ? (char.IsLetter(c) ? 2u : 3u) : 4u;

        private static uint Word(ReadOnlySpan<char> text, ReadOnlySpan<int> begins, ReadOnlySpan<int> ends, int token)
        {
            uint hash = 2166136261;
            for (int i = begins[token]; i <= ends[token]; i++) { hash = (hash ^ text[i]) * 16777619; }
            return hash;
        }

        private static uint Mix(uint a, uint b) => (a ^ (b + 0x9E3779B9 + (a << 6) + (a >> 2))) * 0x85EBCA6B;

        private static int Bucket(uint template, uint value)
        {
            uint h = Mix(template * 0xCC9E2D51, value);
            h ^= h >> 15; h *= 0x2C1B3C6D; h ^= h >> 13;
            return (int)(h & (BUCKETS - 1));
        }
    }
}
