using MessagePack;
using Mosaik.Core;
using SerializerFoundation;
using System;
using System.Buffers;
using System.Collections.Generic;
using System.IO;
using System.Text;

namespace Catalyst
{
    /// <summary>
    /// A <see cref="Document"/> whose backing collections are rented from a <see cref="DocumentPool"/>
    /// instead of being allocated per document. It behaves exactly like a <see cref="Document"/> - the
    /// same <see cref="Span"/> / <see cref="IToken"/> API reads it, and any code taking a
    /// <see cref="Document"/> or an <see cref="IDocument"/> accepts one - but the caller owns its
    /// lifetime: once the document has been consumed (or serialized with
    /// <see cref="SerializeAsMessagePack(Stream, MessagePackSerializerOptions)"/>) it must go back to
    /// the pool through <see cref="Return"/>.
    /// </summary>
    /// <remarks>
    /// After <see cref="Return"/> the instance and everything reachable from it belong to the pool
    /// again, so reading a returned document - or a <see cref="Span"/>/<see cref="IToken"/> still
    /// pointing at it - reads whatever the next renter wrote. Keep something past the return by
    /// materializing it first: <see cref="Document.Clone"/> for a plain <see cref="Document"/>, or
    /// <see cref="Document.ToImmutable"/> for an <see cref="ImmutableDocument"/>.
    /// A pooled document is deliberately *not* part of the <c>IDocument</c> MessagePack union, so
    /// <c>MessagePackSerializer.Serialize&lt;IDocument&gt;(pooled)</c> is not supported - use
    /// <see cref="SerializeAsMessagePack(Stream, MessagePackSerializerOptions)"/>, which writes the
    /// same bytes the <see cref="Document"/> formatter would, without allocating on the way.
    /// </remarks>
    public sealed class PooledDocument : Document
    {
        private readonly DocumentPool          m_pool;
        private readonly TokenBoundsComparer   m_overlapComparer;

        internal PooledDocument(DocumentPool pool) : base(initializeCollections: false)
        {
            m_pool            = pool;
            m_overlapComparer = new TokenBoundsComparer();
        }

        /// <summary>Gets the pool this document was rented from.</summary>
        public DocumentPool Pool => m_pool;

        /// <summary>
        /// Returns this document and every collection it holds to the pool it came from. Equivalent to
        /// <c>Pool.Return(this)</c>.
        /// </summary>
        public void Return() => m_pool.Return(this);

        /// <summary>
        /// Reserves room for <paramref name="expectedSpanCount"/> spans, so a document deserialized from
        /// storage - where the span count is known up front - does not re-grow its two span lists on the way in.
        /// </summary>
        /// <param name="expectedSpanCount">The number of spans about to be added.</param>
        public void ReserveSpans(int expectedSpanCount)
        {
            if (expectedSpanCount <= 0) return;

            if (SpanBounds.Capacity < expectedSpanCount) { SpanBounds.Capacity = expectedSpanCount; }
            if (TokensData.Capacity < expectedSpanCount) { TokensData.Capacity = expectedSpanCount; }
        }

        /// <inheritdoc />
        /// <remarks>
        /// An empty list the pool handed back too small is swapped for one the pool sized for this span,
        /// rather than grown - growing it allocates the array the pool exists to hand over. The pool answers
        /// a rent it cannot satisfy with the nearest thing it has rather than with nothing, so the swap is
        /// not on its own a guarantee: the base call is what makes the capacity certain, and it is a no-op
        /// whenever the swap did its job.
        /// </remarks>
        public override void ReserveTokens(int spanIndex, int expectedTokenCount)
        {
            var current = TokensData[spanIndex];

            if (current.Count == 0 && current.Capacity < expectedTokenCount)
            {
                TokensData[spanIndex] = m_pool.RentTokenData(expectedTokenCount);
                m_pool.ReturnTokenData(current);
            }

            base.ReserveTokens(spanIndex, expectedTokenCount);
        }

        /// <inheritdoc />
        public override Span AddSpan(int begin, int end)
        {
            SpanBounds.Add(m_pool.RentSpanBounds(begin, end));
            TokensData.Add(m_pool.RentTokenData());

            return new Span(this, SpanBounds.Count - 1);
        }

        /// <inheritdoc />
        public override void Clear()
        {
            for (int i = 0; i < SpanBounds.Count; i++)
            {
                m_pool.ReturnSpanBounds(SpanBounds[i]);
            }

            for (int i = 0; i < TokensData.Count; i++)
            {
                m_pool.ReturnTokenData(TokensData[i]);
            }

            SpanBounds.Clear();
            TokensData.Clear();
        }

        /// <summary>
        /// Same result as <see cref="Document.RemoveOverlapingTokens"/> - one token per distinct lower
        /// bound, the longest one, earliest wins on a tie - reached with a rented index array and a
        /// rented replacement list so a re-tokenization costs no allocation.
        /// </summary>
        public override void RemoveOverlapingTokens()
        {
            for (int i = 0; i < TokensData.Count; i++)
            {
                var tokens = TokensData[i];
                int count  = tokens.Count;

                if (count < 2) continue;

                var order = ArrayPool<int>.Shared.Rent(count);

                try
                {
                    for (int j = 0; j < count; j++)
                    {
                        order[j] = j;
                    }

                    m_overlapComparer.Tokens = tokens;
                    Array.Sort(order, 0, count, m_overlapComparer);
                    m_overlapComparer.Tokens = null;

                    var kept         = m_pool.RentTokenData();
                    int lastKeptLow  = int.MinValue;

                    for (int j = 0; j < count; j++)
                    {
                        var token = tokens[order[j]];

                        if (j > 0 && token.LowerBound == lastKeptLow) continue;

                        lastKeptLow = token.LowerBound;
                        kept.Add(token);
                    }

                    m_pool.ReturnTokenData(tokens);
                    TokensData[i] = kept;
                }
                finally
                {
                    ArrayPool<int>.Shared.Return(order);
                }
            }
        }

        internal override void AddEntityTypeToToken(int tokenIndex, int spanIndex, EntityType entityType)
        {
            long ix = GetPooledTokenIndex(spanIndex, tokenIndex);

            if (!EntityData.TryGetValue(ix, out var entityList))
            {
                entityList = m_pool.RentEntityTypes();
                EntityData.Add(ix, entityList);
            }

            entityList.Add(entityType);
        }

        internal override void RemoveEntityTypeFromToken(int tokenIndex, int spanIndex, int entityIndex)
        {
            long ix = GetPooledTokenIndex(spanIndex, tokenIndex);

            if (!EntityData.TryGetValue(ix, out var entityList)) throw new Exception("No entities to update");

            entityList.RemoveAt(entityIndex);

            if (entityList.Count == 0) { RemoveEntityList(ix, entityList); }
        }

        internal override void RemoveEntityTypeFromToken(int tokenIndex, int spanIndex, string entityType)
        {
            long ix = GetPooledTokenIndex(spanIndex, tokenIndex);

            if (!EntityData.TryGetValue(ix, out var entityList)) throw new Exception("No entities to update");

            entityList.RemoveAll(et => et.Type == entityType);

            if (entityList.Count == 0) { RemoveEntityList(ix, entityList); }
        }

        internal override void ClearEntityTypesFromToken(int tokenIndex, int spanIndex)
        {
            long ix = GetPooledTokenIndex(spanIndex, tokenIndex);

            if (EntityData.TryGetValue(ix, out var entityList)) { RemoveEntityList(ix, entityList); }
        }

        internal override Dictionary<string, string> GetTokenMetadata(int tokenIndex, int spanIndex)
        {
            long ix = GetPooledTokenIndex(spanIndex, tokenIndex);

            if (TokenMetadata.TryGetValue(ix, out var dict)) return dict;

            dict = m_pool.RentMetadata();
            TokenMetadata.Add(ix, dict);

            return dict;
        }

        private void RemoveEntityList(long ix, List<EntityType> entityList)
        {
            EntityData.Remove(ix);
            m_pool.ReturnEntityTypes(entityList);
        }

        private static long GetPooledTokenIndex(int spanIndex, int tokenIndex)
        {
            return (long)spanIndex << 32 | (long)(uint)tokenIndex;
        }

        /// <summary>
        /// Writes this document to <paramref name="stream"/> in the same MessagePack layout the
        /// <see cref="Document"/> formatter produces, so it can be read back with
        /// <c>MessagePackSerializer.Deserialize&lt;Document&gt;</c> or with
        /// <see cref="DocumentPool.RentFromMessagePack(Stream, MessagePackSerializerOptions)"/>.
        /// </summary>
        /// <param name="stream">The stream to write to.</param>
        /// <param name="options">Serializer options; <see cref="MessagePackSerializerOptions.Default"/> when null.</param>
        public void SerializeAsMessagePack(Stream stream, MessagePackSerializerOptions options = null)
        {
            var buffer = m_pool.RentBufferWriter();

            try
            {
                SerializeAsMessagePack(buffer, options);

                stream.Write(buffer.WrittenSpan);
            }
            finally
            {
                m_pool.ReturnBufferWriter(buffer);
            }
        }

        /// <summary>
        /// Writes this document to <paramref name="buffer"/> in the same MessagePack layout the
        /// <see cref="Document"/> formatter produces.
        /// </summary>
        /// <param name="buffer">The buffer to write to.</param>
        /// <param name="options">Serializer options; <see cref="MessagePackSerializerOptions.Default"/> when null.</param>
        public void SerializeAsMessagePack(IBufferWriter<byte> buffer, MessagePackSerializerOptions options = null)
        {
            var writeBuffer = new BufferWriterWriteBuffer(buffer);

            try
            {
                SerializeAsMessagePack(ref writeBuffer, options);

                writeBuffer.Flush();
            }
            finally
            {
                writeBuffer.Dispose();
            }
        }

        /// <summary>
        /// Writes this document into an existing write buffer, for callers embedding the document inside a
        /// larger message.
        /// </summary>
        /// <param name="buffer">The buffer to write to.</param>
        /// <param name="options">Serializer options; <see cref="MessagePackSerializerOptions.Default"/> when null.</param>
        public void SerializeAsMessagePack<TWriteBuffer>(ref TWriteBuffer buffer, MessagePackSerializerOptions options = null)
            where TWriteBuffer : struct, IWriteBuffer, allows ref struct
        {
            options = ForEmbeddedValues(options);

            buffer.WriteArrayHeader(9);

            MessagePackSerializer.Serialize(ref buffer, Language, options);

            //Written from the span so a document over a slice of a larger buffer is not turned into a string
            if (IsValueNull) { buffer.WriteNil(); } else { WriteString(ref buffer, ValueAsSpan); }

            buffer.WriteArrayHeader(TokensData.Count);
            for (int i = 0; i < TokensData.Count; i++)
            {
                var spanData = TokensData[i];

                buffer.WriteArrayHeader(spanData.Count);
                for (int j = 0; j < spanData.Count; j++)
                {
                    var td = spanData[j];

                    //Written field by field rather than through the TokenData formatter, whose Bounds
                    //getter allocates an int[2] per token.
                    buffer.WriteArrayHeader(8);
                    buffer.WriteArrayHeader(2);
                    buffer.WriteInt32(td.LowerBound);
                    buffer.WriteInt32(td.UpperBound);
                    MessagePackSerializer.Serialize(ref buffer, td.Tag, options);
                    buffer.WriteInt32(td.Hash);
                    buffer.WriteInt32(td.IgnoreCaseHash);
                    buffer.WriteInt32(td.Head);
                    buffer.WriteSingle(td.Frequency);
                    buffer.WriteString(td.DependencyType);
                    buffer.WriteString(td.Replacement);
                }
            }

            buffer.WriteArrayHeader(SpanBounds.Count);
            for (int i = 0; i < SpanBounds.Count; i++)
            {
                var bounds = SpanBounds[i];

                buffer.WriteArrayHeader(bounds.Length);
                for (int j = 0; j < bounds.Length; j++)
                {
                    buffer.WriteInt32(bounds[j]);
                }
            }

            WriteStringMap(ref buffer, Metadata);

            MessagePackSerializer.Serialize(ref buffer, UID, options);

            if (Labels is null)
            {
                buffer.WriteNil();
            }
            else
            {
                buffer.WriteArrayHeader(Labels.Count);
                for (int i = 0; i < Labels.Count; i++)
                {
                    buffer.WriteString(Labels[i]);
                }
            }

            if (EntityData is null)
            {
                buffer.WriteNil();
            }
            else
            {
                buffer.WriteMapHeader(EntityData.Count);
                foreach (var kv in EntityData)
                {
                    buffer.WriteInt64(kv.Key);

                    if (kv.Value is null)
                    {
                        buffer.WriteNil();
                        continue;
                    }

                    buffer.WriteArrayHeader(kv.Value.Count);
                    for (int i = 0; i < kv.Value.Count; i++)
                    {
                        var et = kv.Value[i];

                        buffer.WriteArrayHeader(4);
                        buffer.WriteString(et.Type);
                        MessagePackSerializer.Serialize(ref buffer, et.Tag, options);
                        WriteStringMap(ref buffer, et.Metadata);
                        MessagePackSerializer.Serialize(ref buffer, et.TargetUID, options);
                    }
                }
            }

            if (TokenMetadata is null)
            {
                buffer.WriteNil();
            }
            else
            {
                buffer.WriteMapHeader(TokenMetadata.Count);
                foreach (var kv in TokenMetadata)
                {
                    buffer.WriteInt64(kv.Key);
                    WriteStringMap(ref buffer, kv.Value);
                }
            }
        }

        /// <summary>
        /// The options the embedded values (language, tags, UIDs) are written and read with: a compressing
        /// processor applies to a whole message, never to a value inside one.
        /// </summary>
        internal static MessagePackSerializerOptions ForEmbeddedValues(MessagePackSerializerOptions options)
        {
            options ??= MessagePackSerializerOptions.Default;

            return options.MessageProcessor is null && !options.RejectTrailingData
                ? options
                : options with { MessageProcessor = null, RejectTrailingData = false };
        }

        private static void WriteString<TWriteBuffer>(ref TWriteBuffer buffer, ReadOnlySpan<char> value)
            where TWriteBuffer : struct, IWriteBuffer, allows ref struct
        {
            var    length = Encoding.UTF8.GetByteCount(value);
            byte[] rented = null;

            Span<byte> utf8 = length <= 512 ? stackalloc byte[512] : (rented = ArrayPool<byte>.Shared.Rent(length));

            try
            {
                var written = Encoding.UTF8.GetBytes(value, utf8);

                buffer.WriteString(utf8.Slice(0, written));
            }
            finally
            {
                if (rented is object) ArrayPool<byte>.Shared.Return(rented);
            }
        }

        private static void WriteStringMap<TWriteBuffer>(ref TWriteBuffer buffer, Dictionary<string, string> map)
            where TWriteBuffer : struct, IWriteBuffer, allows ref struct
        {
            if (map is null)
            {
                buffer.WriteNil();
                return;
            }

            buffer.WriteMapHeader(map.Count);
            foreach (var kv in map)
            {
                buffer.WriteString(kv.Key);
                buffer.WriteString(kv.Value);
            }
        }

        /// <summary>
        /// Orders token indexes by lower bound ascending, then upper bound descending, then original
        /// position - the total order <see cref="Document.RemoveOverlapingTokens"/> reaches with a stable
        /// LINQ sort. Kept as an instance so the comparison costs no closure per call.
        /// </summary>
        private sealed class TokenBoundsComparer : IComparer<int>
        {
            internal List<TokenData> Tokens;

            public int Compare(int x, int y)
            {
                var a = Tokens[x];
                var b = Tokens[y];

                if (a.LowerBound != b.LowerBound) return a.LowerBound < b.LowerBound ? -1 : 1;
                if (a.UpperBound != b.UpperBound) return a.UpperBound > b.UpperBound ? -1 : 1;

                return x.CompareTo(y);
            }
        }
    }
}
