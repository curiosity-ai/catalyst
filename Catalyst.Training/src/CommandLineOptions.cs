using CommandLine;
using System;

namespace Catalyst.Training
{
    public class CommandLineOptions
    {
        [Option('s', "storage", Required = true, HelpText = "Path to store data")]
        public string DiskStoragePath { get; set; }

        [Option("languagedir", Required = true, HelpText = "Path to the languages directory in the Catalyst project")]
        public string LanguagesDirectory { get; set; }
        

        [Option("ud", HelpText = "Path to the Universal Dependencies folder")]
        public string UniversalDependenciesPath { get; set; }

        [Option("ontonotes", HelpText = "Path to the Ontonotes data folder")]
        public string OntonotesPath { get; set; }

        [Option("langdetect", HelpText = "Path to FastText language detection sentences.csv file")]
        public string FastTextLanguageSentencesPath { get; set; }

        [Option("cld3", HelpText = "Path to cld3 language detection json files")]
        public string LanguageJsonPath { get; set; }

        [Option("wikiner", HelpText = "Path to WikiNER training data")]
        public string WikiNERPath { get; set; }

        [Option("spacylookups", HelpText = "Path to the https://github.com/explosion/spacy-lookups-data repository root folder")]
        public string SpacyLookupsData { get; set; }
        
        [Option("holdoffhungerdata", HelpText = "Path to the https://github.com/HoldOffHunger/convert-british-to-american-spellings/ repository root folder")]
        public string HoldOffHungerData { get; set; }

        [Option("icudictionaries", HelpText = "Path to the icu4c/source/data/brkitr/dictionaries folder of https://github.com/unicode-org/icu")]
        public string IcuDictionaries { get; set; }

        [Option("thaisentences", HelpText = "Path to the *.jsonl files written by scripts/label_thai_sentences.py, to train the Thai sentence model")]
        public string ThaiSentences { get; set; }

        [Option("udthaitud", HelpText = "Path to a clone of https://github.com/UniversalDependencies/UD_Thai-TUD, to train the Thai sentence model")]
        public string UniversalDependenciesThaiTud { get; set; }

        [Option("segmentationdir", HelpText = "Path to write the word dictionaries and the Thai sentence model to, Catalyst/Resources/Segmentation in the Catalyst project")]
        public string SegmentationDirectory { get; set; }

        [Option('t', "token", HelpText = "Upload token for online repository")]
        public string Token { get; set; }
    }
}
