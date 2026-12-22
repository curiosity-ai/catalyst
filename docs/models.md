# Models in Catalyst

Catalyst provides several types of models to handle different NLP tasks. This page explains the most common model types and how to use them.

## Tokenizers

Tokenizers split raw text into individual tokens (words, punctuation, etc.).

### FastTokenizer
The default tokenizer in Catalyst. It is highly efficient and non-destructive.

```csharp
var tokenizer = new FastTokenizer(Language.English);
```

### Languages without spaces between words
Chinese, Japanese, Thai, Lao, Khmer and Burmese need no other tokenizer. `FastTokenizer` checks every text for their characters with a vectorized scan and, when it finds any, hands it to an internal tokenizer that cuts the text where the script changes and splits each stretch into words. This does not depend on the language the tokenizer was created with, and everything in between (Latin words, numbers, URLs, emoji) follows the usual rules.

| Text | How words are found | F1 against UD gold words |
| --- | --- | --- |
| Chinese | ICU's word list, most likely sequence of words | 0.78 (GSD), 0.79 (GSDSimp) |
| Japanese | TinySegmenter's linear model | 0.88 (GSD) |
| Thai | ICU's word list, fewest words | 0.76 (PUD), 0.83 (TUD) |
| Lao, Khmer, Burmese | ICU's word lists, fewest words | not measured |
| Arabic, Hebrew | the usual rules | 0.99 (PADT), 0.97 (HTB), 0.99 (IAHLT wiki) |
| Vietnamese | the usual rules: one token per syllable | 0.75 (VTB) |

Han characters are read as Japanese when kana is next to them or the document is in Japanese, and as Chinese otherwise. The word lists are embedded in the library and each is loaded the first time it is needed; `PrepareWordDictionaries` in `Catalyst.Training` compiles them from ICU's sources.

A spotter entry in these scripts is kept whole when it begins and ends where the segmenter puts a word boundary. If the text around it makes the segmenter cross one of its ends, it is not found.

Marks that always end a sentence (`。` `！` `？` `؟` `۔` `។` `။`) split sentences without a trained model. The trained models only decide the ambiguous marks, such as the full stop.

Thai ends a sentence with nothing but a space, and also puts spaces inside of sentences. `SentenceDetector` has a small embedded linear model that looks at the words around each space, with an F1 of 0.65 (TUD) and 0.70 (PUD): expect about a third of the splits to fall between clauses rather than sentences. It learned from the Thai Universal Dependency Treebank and from Wikipedia paragraphs labelled by a large neural model ([SaT](https://github.com/segment-any-text/wtpsplit), which scores 0.77 and 0.79). `Catalyst.Training/scripts/label_thai_sentences.py` and the `--thaisentences` option of `Catalyst.Training` recreate it.

## Part-of-Speech (POS) Taggers

POS taggers assign grammatical tags (e.g., Noun, Verb, Adjective) to each token. Catalyst uses [Universal Dependencies](https://universaldependencies.org/) for POS tagging.

### AveragePerceptronTagger
A fast and accurate POS tagger based on the averaged perceptron algorithm.

```csharp
var tagger = await AveragePerceptronTagger.FromStoreAsync(Language.English, Version.Latest, "");
```

**Example Output:**

For the sentence: *"The quick brown fox jumps over the lazy dog"*

| Token | POS Tag |
| --- | --- |
| The | DET |
| quick | ADJ |
| brown | ADJ |
| fox | NOUN |
| jumps | VERB |
| over | ADP |
| the | DET |
| lazy | ADJ |
| dog | NOUN |

## Named Entity Recognition (NER)

NER models identify and categorize entities in text (e.g., Names, Organizations, Locations). Catalyst supports three main types:

### 1. Spotter
A gazetteer-like model that matches a predefined set of words or phrases.

```csharp
var spotter = new Spotter(Language.Any, 0, "programming", "ProgrammingLanguage");
spotter.AddEntry("C#");
spotter.AddEntry("Python");
```

**Example Output:**

For the sentence: *"I love coding in C# and Python."*

| Entity | Entity Type |
| --- | --- |
| C# | ProgrammingLanguage |
| Python | ProgrammingLanguage |

### 2. PatternSpotter
A rule-based model that uses complex patterns of tokens to identify entities. Conceptual equivalent of RegEx but on tokens.

```csharp
var isApattern = new PatternSpotter(Language.English, 0, "is-a-pattern", "IsA");
isApattern.NewPattern(
    "Is+Noun",
    mp => mp.Add(
        new PatternUnit(P.Single().WithToken("is").WithPOS(PartOfSpeech.VERB)),
        new PatternUnit(P.Multiple().WithPOS(PartOfSpeech.NOUN, PartOfSpeech.PROPN, PartOfSpeech.DET, PartOfSpeech.ADJ))
));
```

**Example Output:**

For the sentence: *"Catalyst is a high-performance library."*

| Match | Entity Type |
| --- | --- |
| is a high-performance library | IsA |

### 3. AveragePerceptronEntityRecognizer
A statistical model for NER, typically trained on large datasets like WikiNER.

```csharp
var ner = await AveragePerceptronEntityRecognizer.FromStoreAsync(Language.English, Version.Latest, "WikiNER");
```

### Iterating through Entities

Once a document has been processed by an NER model, you can iterate through the captured entities:

```csharp
foreach (var span in doc)
{
    foreach (var entity in span.GetEntities())
    {
        Console.WriteLine($"Entity: {entity.Value} [{entity.EntityType.Type}]");
    }
}
```

Or using LINQ:

```csharp
var entities = doc.SelectMany(span => span.GetEntities());
foreach(var entity in entities)
{
    Console.WriteLine($"Entity: {entity.Value} [{entity.EntityType.Type}]");
}
```

## Embeddings

Embeddings represent words or documents as dense vectors in a continuous vector space.

### FastText
Supports training and using FastText word and document embeddings.

```csharp
var ft = new FastText(Language.English, 0, "my-fasttext-model");
ft.Train(nlp.Process(docs));
```

**Example: Vector Retrieval and Similarity**

```csharp
// Get vector for a word
float[] vector = ft.GetVector("apple", Language.English);

// Compute similarity between two words
float[] vector1 = ft.GetVector("apple", Language.English);
float[] vector2 = ft.GetVector("orange", Language.English);
float similarity = vector1.CosineSimilarityWith(vector2);
```

## Language Detectors

Language detectors identify the language of a given text.

### FastTextLanguageDetector
Uses FastText models for accurate language detection.

```csharp
var detector = await FastTextLanguageDetector.FromStoreAsync(Language.Any, Version.Latest, "");
```

### LanguageDetector
Derived from Google's CLD3 (Compact Language Detector 3).

```csharp
var detector = await LanguageDetector.FromStoreAsync(Language.Any, Version.Latest, "");
```

## Normalizers

Normalizers transform text to a standard form (e.g., lowercasing, removing punctuation).

| Normalizer | Input | Output |
| --- | --- | --- |
| `LowerCaseNormalizer` | *"Hello World"* | *"hello world"* |
| `UpperCaseNormalizer` | *"Hello World"* | *"HELLO WORLD"* |
| `HtmlNormalizer` | *"&lt;b&gt;Hello&lt;/b&gt;"* | *"Hello"* |
| `FoldToAsciiNormalizer` | *"Crème brûlée"* | *"Creme brulee"* |
| `RemovePunctuationNormalizer` | *"Hello, World!"* | *"Hello World"* |

**Usage:**

```csharp
nlp.Add(new LowerCaseNormalizer());
```
