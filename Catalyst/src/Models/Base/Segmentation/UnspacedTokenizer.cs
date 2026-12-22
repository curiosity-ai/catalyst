using Mosaik.Core;
using System;
using System.Buffers;
using System.Threading;
using System.Threading.Tasks;

namespace Catalyst.Models
{
    /// <summary>
    /// Tokenizes text with words that are not separated by spaces. <see cref="FastTokenizer"/> hands over to it
    /// when it detects such text.
    ///
    /// The text is cut where the script changes. A stretch of Chinese, Japanese, Thai, Lao, Khmer or Burmese is
    /// split by <see cref="WordSegmenter"/>; whatever is in between - spaces, punctuation, numbers, Latin words,
    /// URLs, emoji - goes back to the rules of <see cref="FastTokenizer"/>, so it comes out as it would anywhere else.
    /// </summary>
    internal sealed class UnspacedTokenizer
    {
        // The longest word a special case can name here, in tokens and in chars.
        private const int MAX_SPECIAL_CASE_TOKENS = 12;
        private const int MAX_SPECIAL_CASE_CHARS  = 32;

        private readonly FastTokenizer _owner;

        public UnspacedTokenizer(FastTokenizer owner)
        {
            _owner = owner;
        }

        /// <summary>
        /// Appends where to split <paramref name="text"/> to <paramref name="splitPoints"/>.
        /// <paramref name="firstRun"/> is where its first unspaced stretch begins.
        /// </summary>
        public void FindSplitPoints(ReadOnlySpan<char> text, int firstRun, Language documentLanguage, ref SplitPoint[] splitPoints, ref int splitPointsCount, ValueStopwatch sw, CancellationToken cancellationToken)
        {
            var language = documentLanguage == Language.Any || documentLanguage == Language.Unknown ? _owner.Language : documentLanguage;
            var timeout  = FastTokenizer.Timeout;
            var ends     = ArrayPool<int>.Shared.Rent(256);

            try
            {
                int at = 0, runBegin = firstRun, runs = 0;

                while (at < text.Length)
                {
                    if (runs++ % 256 == 0)
                    {
                        if (timeout.Ticks > 0 && sw.GetElapsedTime() > timeout) { throw new TaskCanceledException("Timeout while parsing document"); }
                        cancellationToken.ThrowIfCancellationRequested();
                    }

                    if (runBegin > at)
                    {
                        int first = splitPointsCount;
                        _owner.FindSplitPoints(text.Slice(at, runBegin - at), ref splitPoints, ref splitPointsCount, sw, cancellationToken);

                        for (int i = first; i < splitPointsCount; i++)
                        {
                            var found      = splitPoints[i];
                            splitPoints[i] = new SplitPoint(found.Begin + at, found.End + at, found.Reason);
                        }
                    }

                    if (runBegin == text.Length) { break; }

                    var rest   = text.Slice(runBegin);
                    var script = UnspacedScripts.Of(rest[0]);
                    int length = UnspacedScripts.RunLength(rest, script);

                    if (script != UnspacedScript.ZeroWidthSpace)
                    {
                        if (ends.Length < length)
                        {
                            ArrayPool<int>.Shared.Return(ends);
                            ends = ArrayPool<int>.Shared.Rent(length);
                        }

                        int count = WordSegmenter.Segment(rest.Slice(0, length), script, language, ends);
                        int begin = runBegin;

                        for (int i = 0; i < count; i++)
                        {
                            int end = runBegin + ends[i];
                            FastTokenizer.AddSplitPoint(ref splitPoints, ref splitPointsCount, begin, end - 1, SplitPointReason.Normal);
                            begin = end;
                        }
                    }

                    at = runBegin + length;

                    int next = UnspacedScripts.IndexOf(text.Slice(at));
                    runBegin = next < 0 ? text.Length : at + next;
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(ends);
            }

            if (_owner.HasCustomSpecialCases) { JoinSpecialCases(text, splitPoints, ref splitPointsCount); }
        }

        /// <summary>
        /// Puts back together the words a spotter or the user wants whole, taking the longest one that begins at
        /// each token.
        /// </summary>
        private void JoinSpecialCases(ReadOnlySpan<char> text, SplitPoint[] splitPoints, ref int splitPointsCount)
        {
            var points = splitPoints.AsSpan(0, splitPointsCount);
            points.Sort(static (a, b) => a.Begin != b.Begin ? a.Begin.CompareTo(b.Begin) : a.End.CompareTo(b.End));

            int kept = 0;

            for (int i = 0; i < points.Length;)
            {
                int begin = points[i].Begin;
                int last  = i;

                while (last + 1 < points.Length && last + 1 - i < MAX_SPECIAL_CASE_TOKENS
                       && points[last + 1].Begin == points[last].End + 1
                       && points[last + 1].End - begin < MAX_SPECIAL_CASE_CHARS)
                {
                    last++;
                }

                while (last > i)
                {
                    var word = text.Slice(begin, points[last].End - begin + 1);

                    // A word without any of these scripts already had its chance in the rules it went through.
                    if (UnspacedScripts.IndexOf(word) >= 0 && _owner.IsCustomSpecialCase(word)) { break; }
                    last--;
                }

                points[kept++] = last > i ? new SplitPoint(begin, points[last].End, SplitPointReason.Exception) : points[i];
                i = last + 1;
            }

            splitPointsCount = kept;
        }
    }
}
