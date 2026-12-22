using System;
using System.Buffers;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Catalyst.Models
{
    /// <summary>
    /// A word list as a trie laid out breadth-first in three flat arrays, and the segmentation of a run of text
    /// into the cheapest sequence of its words.
    ///
    /// The children of a node are contiguous and sorted, and those of node n end where those of node n + 1 begin,
    /// so a node costs one char, one offset and one cost byte, and loading is one pass over the stored columns
    /// with nothing to build.
    /// </summary>
    internal sealed class WordDictionary
    {
        /// <summary>What a stretch no word covers costs. Listed words cost 1 to 254, less the more frequent they are.</summary>
        private const int UNKNOWN_COST = 255;

        private const int UNREACHED = int.MaxValue;

        private readonly char[] _chars;       // the char leading into each node
        private readonly int[]  _firstChild;  // node n's children are [_firstChild[n], _firstChild[n + 1])
        private readonly byte[] _costs;       // 0 when no word ends at the node
        private readonly bool   _joinUnknown;

        private readonly int[]  _root;        // the node of each first char, offset by _rootBase, or 0
        private readonly char   _rootBase;

        private WordDictionary(char[] chars, int[] firstChild, byte[] costs, bool joinUnknown)
        {
            _chars       = chars;
            _firstChild  = firstChild;
            _costs       = costs;
            _joinUnknown = joinUnknown;

            int begin = firstChild[0], end = firstChild[1];
            _rootBase = chars[begin];
            _root     = new int[chars[end - 1] - _rootBase + 1];
            for (int n = begin; n < end; n++) { _root[chars[n] - _rootBase] = n; }
        }

        /// <summary>
        /// Splits <paramref name="run"/> into words, writing the exclusive end of each to <paramref name="ends"/>,
        /// which has to be as long as the run. Returns how many there are; together they cover the whole run.
        /// </summary>
        public int Segment(ReadOnlySpan<char> run, Span<int> ends)
        {
            int n      = run.Length;
            var rented = ArrayPool<int>.Shared.Rent(2 * (n + 1));

            // best[i] is the cost of the cheapest split of the first i chars, and from[i] where its last word
            // begins, with the bits flipped when that word is not in the dictionary.
            var best = rented.AsSpan(0, n + 1);
            var from = rented.AsSpan(n + 1, n + 1);
            best.Fill(UNREACHED);
            best[0] = 0;

            for (int i = 0; i < n; i++)
            {
                int cost = best[i];
                if (cost == UNREACHED) { continue; }

                int next = i + 1;
                while (next < n && !UnspacedScripts.CanBreakAt(run, next)) { next++; }

                bool covered = false; // whether the shortest possible word is a listed one

                int node = Root(run[i]);
                int end  = i + 1;
                while (node > 0)
                {
                    int word = _costs[node];
                    if (word != 0 && (end == n || end == next || UnspacedScripts.CanBreakAt(run, end)))
                    {
                        covered |= end == next;
                        if (cost + word < best[end]) { best[end] = cost + word; from[end] = i; }
                    }

                    if (end == n) { break; }
                    node = Child(node, run[end++]);
                }

                if (!covered && cost + UNKNOWN_COST < best[next]) { best[next] = cost + UNKNOWN_COST; from[next] = ~i; }
            }

            // Walks back from the end, so the words come out last first.
            int  count           = 0;
            bool followsUnknown  = false;
            for (int at = n; at > 0;)
            {
                bool unknown = from[at] < 0;
                if (!(unknown && followsUnknown && _joinUnknown)) { ends[count++] = at; }
                followsUnknown = unknown;
                at = unknown ? ~from[at] : from[at];
            }
            ends.Slice(0, count).Reverse();

            ArrayPool<int>.Shared.Return(rented);
            return count;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private int Root(char c)
        {
            int index = c - _rootBase;
            return (uint)index < (uint)_root.Length ? _root[index] : 0;
        }

        // Branch-free binary search: whether two chars that sit side by side also start a word is close to a coin
        // toss, and a mispredicted branch per level costs more than the comparisons do.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private int Child(int node, char c)
        {
            int lo     = _firstChild[node];
            int length = _firstChild[node + 1] - lo;
            if (length == 0) { return 0; }

            ref char chars = ref MemoryMarshal.GetArrayDataReference(_chars);
            while (length > 1)
            {
                int half = length >> 1;
                lo      += Unsafe.Add(ref chars, lo + half - 1) < c ? half : 0;
                length  -= half;
            }
            return Unsafe.Add(ref chars, lo) == c ? lo : 0;
        }

        /// <summary>Reads a dictionary written by <see cref="Write"/>.</summary>
        public static WordDictionary Read(Stream stream)
        {
            using var brotli = new BrotliStream(stream, CompressionMode.Decompress);
            using var buffer = new MemoryStream();
            brotli.CopyTo(buffer);

            var data = new ReadOnlySpan<byte>(buffer.GetBuffer(), 0, (int)buffer.Length);
            int at   = 0;

            bool joinUnknown = data[at++] != 0;
            int  count       = ReadVarint(data, ref at);

            var firstChild = new int[count + 1];
            firstChild[0]  = 1;
            for (int n = 0; n < count; n++) { firstChild[n + 1] = firstChild[n] + ReadVarint(data, ref at); }

            var chars = new char[count];
            for (int n = 0; n < count; n++)
            {
                int previous = 0;
                for (int child = firstChild[n]; child < firstChild[n + 1]; child++)
                {
                    previous    += ReadVarint(data, ref at);
                    chars[child] = (char)previous;
                }
            }

            return new WordDictionary(chars, firstChild, data.Slice(at, count).ToArray(), joinUnknown);
        }

        /// <summary>
        /// Writes a dictionary. <paramref name="joinUnknown"/> makes neighbouring stretches that no word covers
        /// one token, which suits an alphabet but not Han, where a character is a morpheme by itself.
        /// </summary>
        public static void Write(Stream stream, IEnumerable<KeyValuePair<string, byte>> words, bool joinUnknown)
        {
            var sorted = words.OrderBy(w => w.Key, StringComparer.Ordinal).ToArray();

            var childCounts = new MemoryStream();
            var chars       = new MemoryStream();
            var costs       = new MemoryStream();
            int count       = 0;

            // Each queued node is the range of words sharing its prefix; a queue visits them breadth-first.
            var queue = new Queue<(int begin, int end, int depth)>();
            queue.Enqueue((0, sorted.Length, 0));

            while (queue.Count > 0)
            {
                var (begin, end, depth) = queue.Dequeue();
                count++;

                byte cost = 0;
                if (sorted[begin].Key.Length == depth)
                {
                    cost = sorted[begin].Value;
                    if (cost == 0 || cost >= UNKNOWN_COST) { throw new ArgumentException($"The cost of '{sorted[begin].Key}' is out of range"); }
                    begin++;
                }
                costs.WriteByte(cost);

                int children = 0, previous = 0;
                while (begin < end)
                {
                    char c    = sorted[begin].Key[depth];
                    int  next = begin;
                    while (next < end && sorted[next].Key[depth] == c) { next++; }

                    WriteVarint(chars, c - previous);
                    queue.Enqueue((begin, next, depth + 1));
                    previous = c;
                    begin    = next;
                    children++;
                }
                WriteVarint(childCounts, children);
            }

            using var brotli = new BrotliStream(stream, CompressionLevel.SmallestSize, leaveOpen: true);
            brotli.WriteByte(joinUnknown ? (byte)1 : (byte)0);
            WriteVarint(brotli, count);
            foreach (var column in new[] { childCounts, chars, costs })
            {
                column.Position = 0;
                column.CopyTo(brotli);
            }
        }

        private static int ReadVarint(ReadOnlySpan<byte> data, ref int at)
        {
            int value = 0, shift = 0;
            while (true)
            {
                byte b = data[at++];
                value |= (b & 0x7F) << shift;
                if (b < 0x80) { return value; }
                shift += 7;
            }
        }

        private static void WriteVarint(Stream stream, int value)
        {
            while (value >= 0x80) { stream.WriteByte((byte)(value | 0x80)); value >>= 7; }
            stream.WriteByte((byte)value);
        }
    }
}
