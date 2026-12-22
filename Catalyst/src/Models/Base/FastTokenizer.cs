using UID;
using Mosaik.Core;
using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using System.Threading;
using System.Linq;
using System.Buffers;

namespace Catalyst.Models
{
    /// <summary>
    /// Implements a fast, non-destructive tokenizer.
    /// </summary>
    [FormerName("Mosaik.NLU.Models", "SimpleTokenizer")]
    public class FastTokenizer : ITokenizer, IProcess, ICanOptimizeMemory
    {
        /// <summary>Gets or sets a value indicating whether email and URL capture should be disabled.</summary>
        public static bool DisableEmailOrURLCapture { get; set; } = false;
        
        /// <summary>Gets or sets the timeout for tokenization.</summary>
        public static TimeSpan Timeout { get; set; } = TimeSpan.FromHours(1);

        /// <summary>Gets or sets the language supported by the tokenizer.</summary>
        public Language Language { get; set; }
        /// <summary>Gets the type name of the tokenizer.</summary>
        public string Type => typeof(FastTokenizer).FullName;
        /// <summary>Gets the tag of the tokenizer.</summary>
        public string Tag => "";
        /// <summary>Gets the version of the tokenizer.</summary>
        public int Version => 0;

        private readonly Dictionary<int, TokenizationException> _baseSpecialCases;
        private Dictionary<int, TokenizationException> _customSpecialCases;
        // References to the models' own read-only tables, never a copy of them: a spotter over a large
        // catalogue can hold millions of exceptions, and importing it into a pipeline used to duplicate the
        // whole table inside the tokenizer.
        private CompactHash32Set[] _customSimpleSpecialCases;
        private ReaderWriterLockSlim _lockSpecialCases = new();

        // Takes over any text with words that are not separated by spaces (Chinese, Japanese, Thai, ...), whatever
        // the language of this tokenizer. Created the first time such a text shows up; it holds no state besides
        // the reference to this tokenizer, so two threads racing to create it is harmless.
        private UnspacedTokenizer _unspacedTokenizer;

        /// <summary>
        /// Asynchronously loads a <see cref="FastTokenizer"/> from the store.
        /// </summary>
        /// <param name="language">The language.</param>
        /// <param name="version">The version.</param>
        /// <param name="tag">The tag.</param>
        /// <returns>A task that represents the asynchronous operation, containing the loaded tokenizer.</returns>
        public static Task<FastTokenizer> FromStoreAsync(Language language, int version, string tag)
        {
            return Task.FromResult(new FastTokenizer(language));
        }

        /// <summary>
        /// Asynchronously checks if a tokenizer exists for the specified language.
        /// </summary>
        /// <param name="language">The language.</param>
        /// <param name="version">The version.</param>
        /// <param name="tag">The tag.</param>
        /// <returns>A task that represents the asynchronous operation, containing a boolean indicating existence.</returns>
        public static Task<bool> ExistsAsync(Language language, int version, string tag)
        {
            return Task.FromResult(true);
        } // Needs to say it exists, otherwise when calling StoredObjectInfo.ExistsAsync(Language language, int version, string tag), it will fail to load this model

        /// <summary>
        /// Initializes a new instance of the <see cref="FastTokenizer"/> class for the specified language.
        /// </summary>
        /// <param name="language">The language.</param>
        public FastTokenizer(Language language)
        {
            Language = language;
            _baseSpecialCases = TokenizerExceptions.Get(Language);
        }

        /// <inheritdoc />
        public void Process(IDocument document, CancellationToken cancellationToken = default)
        {
            Parse(document, cancellationToken);
        }

        /// <inheritdoc />
        public void Parse(IDocument document, CancellationToken cancellationToken = default)
        {
            //Tokenizing a span adds to what it already holds, which is what the sentence detector needs when it
            //re-adds a document's tokens into the sentences it just cut. For a document that was tokenized
            //before, the same behaviour means a second parse doubles its tokens, a third triples them, and the
            //spans keep pointing at text they no longer describe. Re-tokenizing means replacing, so a document
            //that already has tokens starts again from nothing.
            if (document.TokensCount > 0)
            {
                document.Clear();
            }

            if (document.SpansCount == 0)
            {
                document.AddSpan(0, document.Length - 1);
            }

            foreach (Span s in document.Spans)
            {
                try
                {
                    Parse(s, cancellationToken);
                }
                catch (InvalidOperationException ome)
                {
                    document.Clear();
                    throw new TokenizationFailedException($"Error tokenizing document:\n'{document.Value}'", ome);
                }
                catch (TaskCanceledException tce)
                {
                    document.Clear();
                    throw new TokenizationFailedException($"Timeout tokenizing document:\n'{document.Value}'", tce);
                }
            }
        }

        /// <summary>
        /// Tokenizes the specified text and returns an enumerable of tokens.
        /// </summary>
        /// <param name="text">The text to tokenize.</param>
        /// <param name="cancellationToken">A cancellation token.</param>
        /// <returns>An enumerable of tokens.</returns>
        public IEnumerable<IToken> Parse(string text, CancellationToken cancellationToken = default)
        {
            var tmpDoc = new Document(text);
            Parse(tmpDoc, cancellationToken);
            return tmpDoc.Spans.First().Tokens;
        }

        /// <summary>
        /// Imports special tokenization cases from another process.
        /// </summary>
        /// <param name="process">The process to import special cases from.</param>
        public void ImportSpecialCases(IProcess process)
        {
            if (process is IHasSpecialCases cases)
            {
                _lockSpecialCases.EnterWriteLock();
                try
                {

                    _customSpecialCases ??= new();
                    foreach (var sc in cases.GetSpecialCases())
                    {
                        _customSpecialCases[sc.Key] = sc.Value;
                    }
                }
                finally
                {
                    _lockSpecialCases.ExitWriteLock();
                }
            }

            if (process is IHasSimpleSpecialCases simpleCases)
            {
                var set = simpleCases.GetSimpleSpecialCases();

                // Registered even while empty: the set is filled in place as entries are added to a model that is
                // already in a pipeline, and a set left out here would never be consulted.
                if (set is object)
                {
                    _lockSpecialCases.EnterWriteLock();
                    try
                    {
                        var previous = _customSimpleSpecialCases;
                        int count    = previous?.Length ?? 0;

                        for (int i = 0; i < count; i++)
                        {
                            if (ReferenceEquals(previous[i], set)) { return; } //Already imported, e.g. the same model added to the pipeline twice
                        }

                        var next = new CompactHash32Set[count + 1];
                        for (int i = 0; i < count; i++) { next[i] = previous[i]; }
                        next[count] = set;
                        _customSimpleSpecialCases = next;
                    }
                    finally
                    {
                        _lockSpecialCases.ExitWriteLock();
                    }
                }
            }
        }

        /// <summary>
        /// Adds a custom special case for tokenization.
        /// </summary>
        /// <param name="word">The word to add as a special case.</param>
        /// <param name="exception">The tokenization exception.</param>
        public void AddSpecialCase(string word, TokenizationException exception)
        {
            _lockSpecialCases.EnterWriteLock();
            try
            {
                _customSpecialCases ??= new();
                _customSpecialCases[word.CaseSensitiveHash32()] = exception;
            }
            finally
            {
                _lockSpecialCases.ExitWriteLock();
            }
        }

        /// <inheritdoc />
        public void Parse(Span span, CancellationToken cancellationToken = default)
        {
            var sw = ValueStopwatch.StartNew();
            var textSpan = span.ValueAsSpan;

            _lockSpecialCases.EnterReadLock();
            try
            {
                SplitPoint[] rentedSplitPoints;
                SplitPoint[] splitPoints;
                var splitPointsCount = 0;

                int unspacedBegin = UnspacedScripts.IndexOf(textSpan);

                if (unspacedBegin < 0)
                {
                    rentedSplitPoints = splitPoints = ArrayPool<SplitPoint>.Shared.Rent(textSpan.Length / 4);
                    FindSplitPoints(textSpan, ref splitPoints, ref splitPointsCount, sw, cancellationToken);
                }
                else
                {
                    //Words are not separated by spaces in (some of) this text, so there is about one every two chars
                    rentedSplitPoints = splitPoints = ArrayPool<SplitPoint>.Shared.Rent(textSpan.Length / 2 + 4);
                    var unspacedTokenizer = _unspacedTokenizer ??= new UnspacedTokenizer(this);
                    unspacedTokenizer.FindSplitPoints(textSpan, unspacedBegin, span.Language, ref splitPoints, ref splitPointsCount, sw, cancellationToken);
                }

                AddTokens(span, textSpan, splitPoints, splitPointsCount, sw, cancellationToken);

                ArrayPool<SplitPoint>.Shared.Return(rentedSplitPoints);
            }
            finally
            {
                _lockSpecialCases.ExitReadLock();
            }
        }

        /// <summary>
        /// Finds where to split a text whose words are separated by whitespace, appending to
        /// <paramref name="splitPoints"/>. Called with the special cases locked for reading.
        /// </summary>
        internal void FindSplitPoints(ReadOnlySpan<char> textSpan, ref SplitPoint[] splitPoints, ref int splitPointsCount, ValueStopwatch sw, CancellationToken cancellationToken)
        {
            var timeout = Timeout;
            int firstSplitPoint = splitPointsCount;

            var customSpecialCases = _customSpecialCases;
            var customSimpleSpecialCases = _customSimpleSpecialCases;
            var baseSpecialCases = _baseSpecialCases;

            //TODO: Finish conversion to tokenize also on BracketsCharacters

            //var separators = CharacterClasses.WhitespacesAndBracketsCharacters;
            var separators = CharacterClasses.WhitespaceCharacters;

            bool hasEmoji = false;

            for (int i = 0; i < textSpan.Length - 1; i++)
            {
                if (textSpan.Slice(i).IsEmoji(out _))
                {
                    hasEmoji = true; break;
                }
            }

            var infixLocation = _infixLocation ??= new List<(int index, int length)>();

            int offset = 0, sufix_offset = 0;
            int checkEvery = 0;
            bool insideSingleQuotes = false;
            while (true)
            {
                if (splitPointsCount - firstSplitPoint > textSpan.Length)
                {
                    throw new InvalidOperationException(); //If we found more splitting points than actual characters on the span, we hit a bug in the tokenizer
                }

                if (checkEvery++ % 1024 == 0)
                {
                    if (timeout.Ticks > 0 && sw.GetElapsedTime() > timeout)
                    {
                        throw new TaskCanceledException("Timeout while parsing document");
                    }
                    cancellationToken.ThrowIfCancellationRequested();
                }

                offset += sufix_offset;
                sufix_offset = 0;
                if (offset > textSpan.Length) { break; }
                
                var splitPoint = textSpan.IndexOfAny(separators, offset);

                ReadOnlySpan<char> candidate;

                //TODO: Finish conversion to tokenize also on BracketsCharacters
                //if (splitPoint >= 0)
                //{
                //    var c = textSpan[splitPoint];
                //    switch (c)
                //    {
                //        case '(':
                //        case ')':
                //        case '[':
                //        case ']':
                //        case '{':
                //        case '}':
                //        {
                //            AddSplitPoint(ref splitPoints, ref splitPointsCount, offset, splitPoint, SplitPointReason.Parenthesis);
                //            offset++; continue;
                //        }
                //    }
                //}


                if (splitPoint == offset)
                {
                    //Happens on sequential separators
                    offset++; continue;
                }

                if (splitPoint < 0)
                {
                    candidate = textSpan.Slice(offset);
                    splitPoint = offset + candidate.Length;
                    if (candidate.Length == 0) { break; }
                }
                else
                {
                    candidate = textSpan.Slice(offset, splitPoint - offset);
                }

                //Special case to split also at emojis
                if (hasEmoji)
                {
                    for (int i = 0; i < (candidate.Length - 1); i++)
                    {
                        if (candidate.Slice(i).IsEmoji(out var emojiLength))
                        {
                            if (i == 0)
                            {
                                splitPoint = offset + emojiLength - 1;
                                candidate = candidate.Slice(0, emojiLength);
                            }
                            else
                            {
                                // The word ends right before the emoji, so the split point is the emoji's first char.
                                // Nothing sits between the two, unlike the whitespace a split point normally names,
                                // so the one char the loop skips past a split point is given back here. Ending the
                                // word one char earlier instead would drop its last letter ("door😀" -> "doo").
                                splitPoint = offset + i;
                                sufix_offset = -1;
                                candidate = candidate.Slice(0, i);
                            }
                            break;
                        }
                    }
                }

                while (!candidate.IsEmpty)
                {
                    int hash = candidate.CaseSensitiveHash32();
                    if ((customSpecialCases is object && customSpecialCases.ContainsKey(hash)) ||
                        IsSimpleSpecialCase(customSimpleSpecialCases, hash)
                        || baseSpecialCases.ContainsKey(hash))
                    {
                        AddSplitPoint(ref splitPoints, ref splitPointsCount, offset, splitPoint - 1, SplitPointReason.Exception);
                        candidate = new ReadOnlySpan<char>();
                        offset = splitPoint + 1;
                        continue;
                    }
                    else if (candidate.IsLikeURLorEmail())
                    {
                        AddSplitPoint(ref splitPoints, ref splitPointsCount, offset, splitPoint - 1, SplitPointReason.EmailOrUrl);
                        candidate = new ReadOnlySpan<char>();
                        offset = splitPoint + 1;
                        continue;
                    }
                    else if (hasEmoji && candidate.IsEmoji(out var emojiLength))
                    {
                        AddSplitPoint(ref splitPoints, ref splitPointsCount, offset, offset + emojiLength - 1, SplitPointReason.Emoji);
                        candidate = candidate.Slice(emojiLength);
                        offset += emojiLength;
                        continue;
                    }
                    else
                    {
                        if (candidate.Length == 1)
                        {
                            if (!IsDirectionMark(candidate[0])) { AddSplitPoint(ref splitPoints, ref splitPointsCount, offset, offset, SplitPointReason.SingleChar); }
                            candidate = new ReadOnlySpan<char>();
                            offset = splitPoint + 1;
                            continue;
                        }

                        if (!candidate.IsAllLetterOrDigit())
                        {
                            if (candidate.IsSentencePunctuation() || candidate.IsHyphen() || candidate.IsSymbol())
                            {
                                AddSplitPoint(ref splitPoints, ref splitPointsCount, offset, splitPoint - 1, SplitPointReason.Punctuation);
                                candidate = new ReadOnlySpan<char>();
                                offset = splitPoint + 1;
                                continue;
                            }

                            //Invisible, and around a word rather than part of it
                            if (IsDirectionMark(candidate[0]))
                            {
                                candidate = candidate.Slice(1);
                                offset++;
                                continue;
                            }

                            if (IsDirectionMark(candidate[candidate.Length - 1]))
                            {
                                candidate = candidate.Slice(0, candidate.Length - 1);
                                splitPoint--;
                                sufix_offset++;
                                continue;
                            }

                            int prefixLocation = FindPrefix(candidate);
                            if (prefixLocation >= 0)
                            {
                                insideSingleQuotes |= candidate[prefixLocation] == '\'';
                                AddSplitPoint(ref splitPoints, ref splitPointsCount, offset + prefixLocation, offset + prefixLocation, SplitPointReason.Prefix);
                                candidate = candidate.Slice(prefixLocation + 1);
                                offset += prefixLocation + 1;
                                continue;
                            }

                            var (sufixIndex, sufixLength) = FindSufix(candidate);

                            if (sufixIndex > -1 && candidate[candidate.Length - 1] == '\'')
                            {
                                if (!insideSingleQuotes && EndsWithGeresh(candidate)) { sufixIndex = -1; }
                                insideSingleQuotes = false;
                            }

                            if (sufixIndex > -1)
                            {
                                AddSplitPoint(ref splitPoints, ref splitPointsCount, offset + sufixIndex, offset + sufixIndex + sufixLength - 1, SplitPointReason.Sufix);
                                candidate = candidate.Slice(0, sufixIndex);
                                splitPoint = offset + sufixIndex;
                                sufix_offset += sufixLength;
                                continue;
                            }

                            bool endsQuote = splitPoint < textSpan.Length && textSpan[splitPoint] == '"' && (offset == 0 || textSpan[offset - 1] != '"');
                            FindInfix(candidate, infixLocation, endsQuote);
                            if (infixLocation.Count > 0)
                            {
                                int in_offset = offset;

                                foreach (var (index, length) in infixLocation)
                                {
                                    if ((offset + index - 1) >= in_offset)
                                    {
                                        AddSplitPoint(ref splitPoints, ref splitPointsCount, in_offset, offset + index - 1, SplitPointReason.Infix);
                                    }

                                    //Test if the remaining is not an exception first
                                    if ((in_offset - offset + index) <= candidate.Length)
                                    {
                                        var rest = candidate.Slice(in_offset - offset + index);
                                        int hashRest = rest.CaseSensitiveHash32();

                                        if ((customSpecialCases is object && customSpecialCases.ContainsKey(hashRest)) ||
                                            IsSimpleSpecialCase(customSimpleSpecialCases, hashRest) ||
                                            baseSpecialCases.ContainsKey(hashRest))
                                        {
                                            in_offset = offset + index;
                                            break;
                                        }
                                    }
                                    in_offset = offset + index + length;
                                    AddSplitPoint(ref splitPoints, ref splitPointsCount, offset + index, offset + index + length - 1, SplitPointReason.Infix);
                                }

                                candidate = candidate.Slice(in_offset - offset);

                                offset = in_offset;
                                continue;
                            }
                        }
                    }

                    AddSplitPoint(ref splitPoints, ref splitPointsCount, offset, splitPoint - 1, SplitPointReason.Normal);
                    candidate = new ReadOnlySpan<char>();
                    offset = splitPoint + 1;
                }
            }
        }

        private void AddTokens(Span span, ReadOnlySpan<char> textSpan, SplitPoint[] splitPoints, int splitPointsCount, ValueStopwatch sw, CancellationToken cancellationToken)
        {
            var timeout = Timeout;
            int checkEvery = 0;

            var customSpecialCases = _customSpecialCases;
            var customSimpleSpecialCases = _customSimpleSpecialCases;
            var baseSpecialCases = _baseSpecialCases;

            int spanBegin = span.Begin;
            int pB = int.MinValue, pE = int.MinValue;
            span.ReserveTokens(splitPointsCount);

#if NET5_0_OR_GREATER
            var sortedSplitPoints = splitPoints.AsSpan(0, splitPointsCount);
            if(splitPointsCount > 0)
            {
                System.MemoryExtensions.Sort(sortedSplitPoints , _splitPointSorter);
            }
#else
            var sortedSplitPoints = new List<SplitPoint>(splitPointsCount);
            foreach(var sp in splitPoints.AsSpan(0, splitPointsCount))
            {
                sortedSplitPoints.Add(sp);
            }

            sortedSplitPoints.Sort(_splitPointSorter);
#endif

            foreach (var sp in sortedSplitPoints)
            {
                if (checkEvery++ % 1024 == 0)
                {
                    if (timeout.Ticks > 0 && sw.GetElapsedTime() > timeout)
                    {
                        throw new TaskCanceledException("Timeout while parsing document");
                    }
                    cancellationToken.ThrowIfCancellationRequested();
                }

                int b = sp.Begin;
                int e = sp.End;

                if (pB == b && pE == e) { continue; }

                pB = b; pE = e;

                if (b > e)
                {
#if DEBUG
                    throw new InvalidOperationException($"Error processing text: '{span.Value}', found token with begin={b} and end={e}");
#else
                    continue; //Ignore this token
#endif
                }

                while (char.IsWhiteSpace(textSpan[b]) && b < e) { b++; }

                while (char.IsWhiteSpace(textSpan[e]) && e > b) { e--; }

                int hash = textSpan.Slice(b, e - b + 1).CaseSensitiveHash32();

                if (e < b)
                {
                    continue;
                }

                if (IsSimpleSpecialCase(customSimpleSpecialCases, hash))
                {
                    span.AddTokenAsStruct(spanBegin + b, spanBegin + e);
                }
                else if ((customSpecialCases is object && customSpecialCases.TryGetValue(hash, out TokenizationException exp)) || baseSpecialCases.TryGetValue(hash, out exp))
                {
                    if (exp.Replacements is null)
                    {
                        span.AddTokenAsStruct(spanBegin + b, spanBegin + e);
                    }
                    else
                    {
                        //TODO: Tokens begins and ends are being artificially placed here, check in the future how to better handle this
                        int begin2 = spanBegin + b;
                        for (int i = 0; i < exp.Replacements.Length; i++)
                        {
                            //Adds replacement tokens sequentially, consuming one char from the original document at a time, and
                            //using the remaing chars in the last replacement token
                            var tk = span.AddTokenAsStruct(begin2, ((i == exp.Replacements.Length - 1) ? (spanBegin + e) : begin2));
                            tk.Replacement = exp.Replacements[i];
                            begin2++;
                        }
                    }
                }
                else
                {
                    var tk = span.AddTokenAsStruct(spanBegin + b, spanBegin + e);
                    if (sp.Reason == SplitPointReason.EmailOrUrl && !DisableEmailOrURLCapture)
                    {
                        tk.AddEntityType(new EntityType("EmailOrURL", EntityTag.Single));
                    }
                }
            }
        }

        /// <summary>
        /// Whether a model or the user asked for this word to be kept whole. Unlike the exceptions of the language
        /// itself, these can name words that the text does not separate.
        /// </summary>
        internal bool IsCustomSpecialCase(ReadOnlySpan<char> word)
        {
            int hash = word.CaseSensitiveHash32();
            return IsSimpleSpecialCase(_customSimpleSpecialCases, hash) || (_customSpecialCases is object && _customSpecialCases.ContainsKey(hash));
        }

        internal bool HasCustomSpecialCases
        {
            get
            {
                if (_customSpecialCases is object && _customSpecialCases.Count > 0) { return true; }
                if (_customSimpleSpecialCases is object)
                {
                    foreach (var set in _customSimpleSpecialCases)
                    {
                        if (set.Count > 0) { return true; }
                    }
                }
                return false;
            }
        }

        internal static void AddSplitPoint(ref SplitPoint[] splitPoints, ref int splitPointsCount, int start, int end, SplitPointReason reason)
        {
            if (splitPoints.Length == splitPointsCount)
            {
                if(splitPoints.Length == 0) 
                {
                    Array.Resize(ref splitPoints, 4);
                }
                else
                {
                    Array.Resize(ref splitPoints, 2 * splitPoints.Length);
                }
            }
            
            splitPoints[splitPointsCount] = new SplitPoint(start, end, reason);
            
            splitPointsCount++;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static (int index, int len) FindSufix(ReadOnlySpan<char> s)
        {
            if (s.Length < 2) { return (-1, 0); }

            char f = s[s.Length - 1];
            char bf = s[s.Length - 2];

            if (f == '«' && IsHebrewOrArabic(bf))
            {
                //Written right to left, this is the closing one
                return (s.Length - 1, 1);
            }

            if (f == '.')
            {
                if (s.Length > 3 && s[s.Length - 3] == '°' && (bf == 'C' || bf == 'c' || bf == 'F' || bf == 'f' || bf == 'K' || bf == 'k'))
                {
                    //removes final '.' on a sequence of °[C|c|F|f|K|k].
                    return (s.Length - 1, 1);
                }
                else if (char.IsDigit(bf) || char.IsLower(bf) || CharacterClasses.Quotes.Contains(bf) || CharacterClasses.ExtraSufixesCharacters.Contains(bf))
                {
                    if (s.Length < 4)
                    {
                        int c = 0, u = 0, l = 0; // Count the number of dots and upper case
                        for (int i = 0; i < s.Length; i++)
                        {
                            if (s[i] == '.') c++;
                            else if (char.IsUpper(s[i])) u++;
                            else if (char.IsLower(s[i])) l++;
                        }
                        if (u == 1 && c == 1 && l < 3) { return (-1, 0); } // Handles abbreviations on the form of Ul. or Ull.
                    }

                    //removes final '.' on a sequence of [0-9|a-z|{Quotes}|{Extra}].
                    return (s.Length - 1, 1);
                }
                else if (bf == '.')
                {
                    return (s.Length - 1, 1);
                }
                else if ((char.IsLetter(bf) && !char.IsUpper(bf)) || IsHebrewOrArabic(bf) || IsDirectionMark(bf)) //In these a word can also end in a vowel mark
                {
                    return (s.Length - 1, 1);
                }
                else if (s.Length > 2)
                {
                    int c = 0, u = 0, l = 0, n = 0; // Count the number of dots, upper case and numbers
                    for (int i = 0; i < s.Length; i++)
                    {
                        if (s[i] == '.') c++;
                        else if (char.IsUpper(s[i])) u++;
                        else if (char.IsLower(s[i])) l++;
                        else if (char.IsDigit(s[i])) n++;
                    }
                    if (u == 1 && c == 1 && l < 3 && n == 0) { return (-1, 0); } // Handles abbreviations on the form of Ul. or Ull.
                    if (n > u)     { return (s.Length - 1, 1); }
                    if (u > c + 1) { return (s.Length - 1, 1); }
                }
            }

            if (char.IsDigit(bf))
            {
                if ((f == '+' || f == '-' || f == '*' || f == '/'))
                {
                    //Remove the final +-*/ symbol on a sequence of [0-9][+-*/]
                    return (s.Length - 1, 1);
                }
                else if (CharacterClasses.CurrencyCharacters.Contains(f))
                {
                    //Remove final currency symbol from [0-9]$
                    return (s.Length - 1, 1);
                }

                //TODO: remove unit from [0-9][{units}]

                //_units = ('km km² km³ m m² m³ dm dm² dm³ cm cm² cm³ mm mm² mm³ ha µm nm yd in ft '
                //          'kg g mg µg t lb oz m/s km/h kmh mph hPa Pa mbar mb MB kb KB gb GB tb '
                //          'TB T G M K % км км² км³ м м² м³ дм дм² дм³ см см² см³ мм мм² мм³ нм '
                //          'кг г мг м/с км/ч кПа Па мбар Кб КБ кб Мб МБ мб Гб ГБ гб Тб ТБ тб')
            }

            if (CharacterClasses.PunctuationCharacters.Contains(f) || CharacterClasses.OtherScriptsPunctuationCharacters.Contains(f))
            {
                //Remove the final punctuation symbol
                return (s.Length - 1, 1);
            }

            if (CharacterClasses.CloseQuotesCharacters.Contains(f))
            {
                //Remove the final closing quotes
                return (s.Length - 1, 1);
            }

            return (-1, 0);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool IsHebrewOrArabic(char c) => c >= '\u0590' && c <= '\u06FF';

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool IsHebrewLetter(char c) => c >= '\u05D0' && c <= '\u05EA';

        /// <summary>The letters Hebrew writes its article, prepositions and conjunctions with, attached to the next word.</summary>
        private static bool IsHebrewPrefix(char c) => c is 'ה' or 'ב' or 'כ' or 'ל' or 'מ' or 'ו' or 'ש';

        /// <summary>Whether an apostrophe that ends the word belongs to it, as in the Hebrew abbreviation "מס'". It could also close a quote.</summary>
        private static bool EndsWithGeresh(ReadOnlySpan<char> s) => s.Length > 1 && s[s.Length - 1] == '\'' && IsHebrewLetter(s[s.Length - 2]);

        /// <summary>The invisible marks that set the direction of the text around them, common in Hebrew and Arabic.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool IsDirectionMark(char c) => c >= '\u061C' && (c == '\u061C' || c == '\u200E' || c == '\u200F' || (c >= '\u202A' && c <= '\u202E') || (c >= '\u2066' && c <= '\u2069'));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int FindPrefix(ReadOnlySpan<char> s)
        {
            if (s.IsEmpty) { return -1; }
            char b = s[0];

            if (CharacterClasses.HyphenCharacters.Contains(b))
            {
                if (s.Length > 1 && !char.IsNumber(s[1]))
                {
                    return 0;
                }
            }

            if (b < 256)
            {
                if (CharacterClasses.ASCIIPrefixesCharacters.Contains(b)) { return 0; }
            }
            else
            {
                if (CharacterClasses.OtherPrefixInfixCharacters.Contains(b) || CharacterClasses.OtherScriptsPunctuationCharacters.Contains(b)) { return 0; }
            }
            return -1;
        }

        private static InfixLocationSorter _infixLocationSorter = new();

        // What follows the mark of a Hebrew acronym is one letter, or a short ending: דו"חות
        private const int MIN_QUOTED_WORD = 4;

        //FindInfix clears it per candidate, so one list per thread does for every span this thread ever parses.
        [ThreadStatic] private static List<(int index, int length)> _infixLocation;
        private sealed class InfixLocationSorter : IComparer<(int index, int length)>
        {
            public int Compare((int index, int length) x, (int index, int length) y)
            {
                //.OrderBy(k => k.index).ThenBy(k => k.length).ToList();
                var ix = x.index.CompareTo(y.index);
                if (ix == 0)
                {
                    return x.length.CompareTo(y.length);
                }
                else
                {
                    return ix;
                }
            }
        }

        private static readonly SplitPointSorter _splitPointSorter = new();
        private sealed class SplitPointSorter : IComparer<SplitPoint>
        {
            public int Compare(SplitPoint x, SplitPoint y)
            {
                //.OrderBy(s => s.Begin).ThenBy(s => s.End)
                var ix = x.Begin.CompareTo(y.Begin);
                if (ix == 0)
                {
                    return x.End.CompareTo(y.End);
                }
                else
                {
                    return ix;
                }
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool IsSimpleSpecialCase(CompactHash32Set[] sets, int hash)
        {
            if (sets is null) { return false; }
            for (int i = 0; i < sets.Length; i++)
            {
                if (sets[i].Contains(hash)) { return true; }
            }
            return false;
        }

        [ThreadStatic] private static List<(int index, int length)> _wouldSplitInfixes;

        /// <summary>
        /// Whether tokenizing <paramref name="candidate"/> on its own would produce more than one token, and
        /// therefore whether a model that wants to match it as a single token has to register a tokenization
        /// exception for it.
        ///
        /// This mirrors the decisions the whitespace-delimited candidate takes in <see cref="Parse"/>, using
        /// the same helpers, so the two cannot drift apart; <c>FastTokenizerSplitPredicateTests</c> pins them
        /// against each other over a wide range of shapes. It matters because "contains something that is not
        /// a letter or a digit" - the test the spotters used to apply - is far broader than what actually
        /// splits: a hyphen, a slash, or a dot between alphanumerics are all kept whole, which is most of a
        /// part-number or product-code catalogue.
        /// </summary>
        internal static bool WouldSplit(ReadOnlySpan<char> candidate, Language language)
        {
            if (candidate.Length <= 1) { return false; }

            // Where these words end is up to a statistical segmenter and the text around them.
            if (UnspacedScripts.IndexOf(candidate) >= 0) { return true; }

            if (candidate.IsAllLetterOrDigit()) { return false; }

            // A word the language already has an exception for is handled by that exception: it stays whole
            // unless the exception replaces it with more than one token, in which case a model that wants it
            // whole does need its own. This is what keeps the emoticon table (":(", ":0", ...) from being
            // duplicated by every model that happens to contain one.
            if (TokenizerExceptions.Get(language).TryGetValue(candidate.CaseSensitiveHash32(), out var known))
            {
                return known.Replacements is object && known.Replacements.Length > 1;
            }

            if (candidate.IsLikeURLorEmail()) { return false; }

            for (int i = 0; i < candidate.Length - 1; i++)
            {
                if (candidate.Slice(i).IsEmoji(out var emojiLength))
                {
                    return emojiLength < candidate.Length;
                }
            }

            if (candidate.IsSentencePunctuation() || candidate.IsHyphen() || candidate.IsSymbol()) { return false; }

            if (IsDirectionMark(candidate[0]) || IsDirectionMark(candidate[candidate.Length - 1])) { return true; } //Not split, but dropped

            if (FindPrefix(candidate) >= 0) { return true; }

            var (sufixIndex, _) = FindSufix(candidate);
            if (sufixIndex > -1 && !EndsWithGeresh(candidate)) { return true; }

            var infixes = _wouldSplitInfixes ??= new List<(int index, int length)>();
            FindInfix(candidate, infixes);
            return infixes.Count > 0;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void FindInfix(ReadOnlySpan<char> s, List<(int index, int length)> infixLocation, bool endsQuote = false)
        {
            infixLocation.Clear();
            FindInfixNoOrder(s, infixLocation, endsQuote);
            infixLocation.Sort(_infixLocationSorter);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void FindInfixNoOrder(ReadOnlySpan<char> s, List<(int index, int length)> infixLocation, bool endsQuote)
        {
            //Split any [...] inside a word

            int L1 = s.Length - 1;
            int index = 0;
            for (int i = 1; i < L1; i++)
            {
                char c = s[i];
                if (((c == '.' || c == '-' || c == '_') && s[i + 1] == c) || c == '…')
                {
                    index = i;
                    if (char.IsLetterOrDigit(s[i - 1]))
                    {
                        while (i < (L1 - 1) && s[i + 1] == c) { i++; }
                        if (i <= L1 && char.IsLetterOrDigit(s[i + 1]))
                        {
                            infixLocation.Add((index, i - index + 1));
                        }
                    }
                }
                else if (c == '.')
                {
                    //split any lower [.] Upper
                    if (char.IsLower(s[i - 1]) && char.IsUpper(s[i + 1]))
                    {
                        infixLocation.Add((i, 1));
                    }
                    else if (!char.IsLetterOrDigit(s[i + 1])) //split any [.] [NOT LETTER NOR DIGIT]
                    {
                        infixLocation.Add((i, 1));
                    }
                }
                else
                {
                    //Split any symbol inside a word
                    if (c < 256 && CharacterClasses.ASCIIInfixCharacters.Contains(c))
                    {
                        if ((c == '"' || c == '\'') && IsHebrewOrArabic(s[i - 1]) && IsHebrewOrArabic(s[i + 1])
                            && !(c == '"' && endsQuote && L1 - i >= MIN_QUOTED_WORD))
                        {
                            continue; //Marks an acronym in Hebrew, like in צה"ל, unless it opens the quote that ends after this word: ב"מיקרוסופט"
                        }
                        if (c == ':' && (i + 1 < L1) && s[i + 1] == '/' && s[i + 2] == '/')
                        {
                            continue;
                        }
                        //if (c == '$')
                        //{
                        //    if ( && ((i > 0 && char.IsLetter(s[i - 1])) || (i < s.Length && char.IsLetter(s[i + 1])))))
                        //    //Handle exceptio for currency symbols like R$, Z$, $U, TT$, RD$, $b BZ$   . List taken from: http://www.xe.com/symbols.php
                        //    //do nothing with them
                        //}
                        //else
                        //{
                        infixLocation.Add((i, 1));
                        //}
                    }
                    else if (c > 256 && (CharacterClasses.SymbolCharacters.Contains(c) || CharacterClasses.OtherScriptsPunctuationCharacters.Contains(c)))
                    {
                        if ((c == '，' || c == '،') && char.IsDigit(s[i - 1]) && char.IsDigit(s[i + 1])) { continue; } //Part of a number
                        infixLocation.Add((i, 1));
                    }
                    else if (i <= 2 && (c == '-' || c == '\u05BE') && char.IsDigit(s[i + 1]) && IsHebrewPrefix(s[0]) && IsHebrewPrefix(s[i - 1]))
                    {
                        infixLocation.Add((i, 1)); //Hebrew joins its prepositions to a number with a hyphen: ב-2007
                    }
                }
            }
        }

        /// <inheritdoc />
        public void OptimizeMemory()
        {
            _customSpecialCases?.TrimExcess();
        }
    }
}
