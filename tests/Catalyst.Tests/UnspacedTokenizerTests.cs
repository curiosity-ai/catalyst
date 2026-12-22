using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using Catalyst.Models;
using Mosaik.Core;
using Xunit;

namespace Catalyst.Tests
{
    public class UnspacedTokenizerTests
    {
        private static string Tokens(string text, Language language, Language? tokenizer = null)
        {
            var document = new Document(text, language);
            new FastTokenizer(tokenizer ?? language).Parse(document);
            return string.Join("|", document.SelectMany(s => s.Tokens).Select(t => t.Value));
        }

        [Theory]
        [InlineData(Language.Chinese, "今天天气很好，我们去公园。", "今天|天气|很好|，|我们|去|公园|。")]
        [InlineData(Language.Japanese, "私の名前は中野です。", "私|の|名前|は|中野|です|。")]
        [InlineData(Language.Thai, "สวัสดีชาวโลก", "สวัสดี|ชาว|โลก")]
        [InlineData(Language.Lao, "ພາສາລາວ", "ພາສາ|ລາວ")]
        [InlineData(Language.Khmer, "ខ្ញុំស្រឡាញ់ភាសាខ្មែរ។", "ខ្ញុំ|ស្រឡាញ់|ភាសាខ្មែរ|។")]
        [InlineData(Language.Burmese, "မြန်မာ\u200Bဘာသာ။", "မြန်မာ|ဘာသာ|။")]
        public void SplitsWords(Language language, string text, string expected)
        {
            Assert.Equal(expected, Tokens(text, language));
        }

        [Theory]
        [InlineData(Language.English)]
        [InlineData(Language.Any)]
        public void IsUsedWhateverTheLanguageOfTheTokenizer(Language tokenizer)
        {
            Assert.Equal("The|word|天气|means|weather|.", Tokens("The word 天气 means weather.", tokenizer));
        }

        [Fact]
        public void LeavesTheRestToTheUsualRules()
        {
            var document = new Document("我在https://example.com/a?b=1上买了3.5公斤的苹果😀iPhone手机（NAS1291-C3M）！！", Language.Chinese);
            new FastTokenizer(Language.Chinese).Parse(document);
            var tokens = document.SelectMany(s => s.Tokens).ToArray();
            var values = tokens.Select(t => t.Value).ToArray();

            foreach (var expected in new[] { "3.5", "公斤", "苹果", "😀", "iPhone", "手机", "（", "NAS1291-C3M", "）", "！" }) { Assert.Contains(expected, values); }
            Assert.Contains(tokens, t => t.Value == "https://example.com/a?b=1" && t.EntityTypes.Any(e => e.Type == "EmailOrURL"));
        }

        [Theory]
        [InlineData("“Curly quotes” — and dashes… and ‘more’ €5 ™")]
        [InlineData("مرحبا بالعالم")]
        [InlineData("Привет, мир")]
        [InlineData("한국어 문서")]
        [InlineData("０１２ ＡＢＣ ๑๒๓ ฿５")]
        [InlineData("")]
        public void TextWithSpacesIsNotDetected(string text)
        {
            Assert.Equal(-1, UnspacedScripts.IndexOf(text));
        }

        [Fact]
        public void EveryCharIsDetectedAsTheScriptItIsIn()
        {
            for (int c = 0; c < 0x10000; c++)
            {
                bool detected = UnspacedScripts.IndexOf(new[] { 'x', (char)c }) == 1;
                Assert.Equal(UnspacedScripts.Of((char)c) != UnspacedScript.None, detected);
            }
        }

        [Fact]
        public void TokensCoverTheTextWhateverItIsMadeOf()
        {
            var pieces = new[] { "东", "京都", "の", "カタカナ", "ﾊﾝｶｸ", "が\u3099", "葛\uDB40\uDD00", "\uD842\uDFB7", "\uD842", "\uDFB7", "ก", "เ", "ำ", "ที่", "ລາ", "ខ្មែ", "\u17D2", "မြန်", "\u1039", "\u200D", "\uFE0F", "\u200B",
                                 " ", "\n", "a", "Bc", "1", ".", "،", "。", "「", "」", "«", "😀", "👨\u200D👩", "\uD83D", "한" };
            var languages = new[] { Language.Any, Language.Chinese, Language.Japanese, Language.Thai, Language.Korean };
            var rng       = new Random(20261222);

            for (int i = 0; i < 20000; i++)
            {
                var text     = string.Concat(Enumerable.Range(0, rng.Next(1, 12)).Select(_ => pieces[rng.Next(pieces.Length)]));
                var language = languages[rng.Next(languages.Length)];
                var document = new Document(text, language);
                new FastTokenizer(language).Parse(document);

                int at = 0;
                foreach (var token in document.SelectMany(s => s.Tokens))
                {
                    Assert.True(token.Begin >= at && token.End >= token.Begin, $"Overlapping tokens in '{text}'");
                    AssertSkippable(text, at, token.Begin);
                    at = token.End + 1;
                }
                AssertSkippable(text, at, text.Length);
            }

            static void AssertSkippable(string text, int from, int to)
            {
                for (int i = from; i < to; i++) { Assert.True(char.IsWhiteSpace(text[i]) || text[i] == '\u200B', $"Lost char {i} of '{text}'"); }
            }
        }

        [Fact]
        public void HanInKoreanStaysWhole()
        {
            Assert.Equal("昌原明谷高等學校|에", Tokens("昌原明谷高等學校에", Language.Korean));
        }

        [Theory]
        [InlineData("هل أنت بخير؟ نعم، شكرا.", "هل|أنت|بخير|؟|نعم|،|شكرا|.")]
        [InlineData("»الحياة«", "»|الحياة|«")]
        [InlineData("سنوياً.", "سنوياً|.")]
        [InlineData("4،1", "4،1")]
        public void SplitsArabicPunctuation(string text, string expected)
        {
            Assert.Equal(expected, Tokens(text, Language.Arabic));
        }

        [Fact]
        public void KeepsHebrewAcronymsWhole()
        {
            Assert.Equal("צה\"ל|הודיע|.", Tokens("צה\"ל הודיע.", Language.Hebrew));
        }

        [Theory]
        [InlineData("北京大学", "他在北京大学学习。")]
        [InlineData("坦格利安", "他是坦格利安家族的人。")]
        [InlineData("T恤衫店", "这家T恤衫店很大。")]
        [InlineData("量子もつれ", "これは量子もつれと呼ばれる。")]
        public void SpotterEntriesAreKeptWhole(string entry, string text)
        {
            var spotter = new Spotter(Language.Any, 0, "", "Entity");
            spotter.AddEntry(entry);

            var nlp = new Pipeline();
            nlp.Add(new FastTokenizer(Language.Any));
            nlp.Add(spotter);

            var document = new Document(text, Language.Any);
            nlp.ProcessSingle(document);

            Assert.Equal(new[] { entry }, document.SelectMany(s => s.GetEntities()).Select(e => e.Value));
        }

        [Theory]
        [InlineData(Language.Chinese, "你好吗？我很好。谢谢", "你好吗？|我很好。|谢谢")]
        [InlineData(Language.Chinese, "他说：“你好！”然后走了。", "他说：“你好！”|然后走了。")]
        [InlineData(Language.Japanese, "「そうですか。」", "「そうですか。」")]
        [InlineData(Language.Japanese, "本当ですか！？はい。", "本当ですか！？|はい。")]
        [InlineData(Language.Chinese, "第3.5节", "第3.5节")]
        [InlineData(Language.Japanese, "本当ですか!?はい。", "本当ですか!?|はい。")]
        public void SplitsSentencesWithoutAModel(Language language, string text, string expected)
        {
            var document = new Document(text, language);
            new FastTokenizer(language).Parse(document);
            new SentenceDetector(language, 0).Parse(document);
            Assert.Equal(expected, string.Join("|", document.Select(s => s.Value)));
        }

        [Theory]
        [InlineData("מס' 5 רח' הרצל, וכו'.", "מס'|5|רח'|הרצל|,|וכו'|.")]
        [InlineData("אמרו 'שלום עולם' לג'ורג'", "אמרו|'|שלום|עולם|'|לג'ורג'")]
        [InlineData("ב-2007 עלו כ-30 בערוץ-7", "ב|-|2007|עלו|כ|-|30|בערוץ-7")]
        [InlineData("עובד ב\"מיקרוסופט\"", "עובד|ב|\"|מיקרוסופט|\"")]
        [InlineData("\"דובר צה\"ל\"", "\"|דובר|צה\"ל|\"")]
        [InlineData("בית-המשפט העליון", "בית-המשפט|העליון")]
        [InlineData("\u200Fשלום\u200F (עולם)\u200E, \u200F טוב\u200F.", "שלום|(|עולם|)|,|טוב|.")]
        public void SplitsHebrew(string text, string expected)
        {
            Assert.Equal(expected, Tokens(text, Language.Hebrew));
        }

        [Theory]
        [InlineData(Language.Thai)]
        [InlineData(Language.Any)]
        public void SplitsThaiSentencesAtSomeSpaces(Language language)
        {
            var document = new Document("ผมชอบกินข้าวผัดมากครับ เมื่อวานนี้ฝนตกหนัก ถนนจึงมีน้ำท่วม", language);
            new FastTokenizer(language).Parse(document);
            int tokens = document.TokensCount;
            new SentenceDetector(language, 0).Parse(document);

            Assert.Equal("ผมชอบกินข้าวผัดมากครับ", document.First().Value);
            Assert.Equal(tokens, document.TokensCount);
        }

        [Fact]
        public async Task ThaiAbbreviationsDoNotEndASentence()
        {
            English.Register();
            var nlp      = await Pipeline.ForAsync(Language.Thai, tagger: false); // falls back to the English sentence detector
            var document = new Document("ในปี พ.ศ. 2560 วันที่ 22 ก.พ. ผู้สื่อข่าว", Language.Thai);
            nlp.ProcessSingle(document);
            Assert.Single(document);
        }

        [Fact]
        public void ManyThreadsCanShareATokenizer()
        {
            var tokenizer = new FastTokenizer(Language.Any);
            var text      = "今天天气很好。私の名前は中野です。สวัสดีชาวโลก";
            var expected  = Tokens(text, Language.Any);

            Parallel.For(0, 2000, _ =>
            {
                var document = new Document(text, Language.Any);
                tokenizer.Parse(document);
                Assert.Equal(expected, string.Join("|", document.SelectMany(s => s.Tokens).Select(t => t.Value)));
            });
        }

        [Fact]
        public void DictionaryPrefersTheCheapestSequenceOfWords()
        {
            using var stream = new MemoryStream();
            WordDictionary.Write(stream, new Dictionary<string, byte> { ["发展"] = 40, ["中国"] = 40, ["国家"] = 40, ["中"] = 60, ["家"] = 90, ["发展中国家"] = 200 }, joinUnknown: false);
            stream.Position = 0;
            var dictionary = WordDictionary.Read(stream);

            Assert.Equal(new[] { 2, 3, 5 }, Segment("发展中国家"));
            Assert.Equal(new[] { 1, 2, 4 }, Segment("猫猫中国"));

            int[] Segment(string text)
            {
                var ends = new int[text.Length];
                return ends.Take(dictionary.Segment(text, ends)).ToArray();
            }
        }
    }
}
