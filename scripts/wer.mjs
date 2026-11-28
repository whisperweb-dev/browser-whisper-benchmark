/**
 * Shared Unicode-aware text normalization and Levenshtein Word Error Rate (WER) scorer.
 *
 * Normalization policy:
 * 1. Strip bracketed non-speech stage cues such as [LAUGHTER] or (audience laughing).
 * 2. Lowercase via Unicode toLowerCase().
 * 3. Expand English contractions used in the benchmark clips (you're -> you are, I'd -> I would, wanna -> want to).
 * 4. Normalize hyphenated "90-page" -> "90 page" and French elisions (d'adresse -> d adresse) uniformly via punctuation split.
 * 5. Keep all Unicode letters and digits (\p{L}\p{N}) so Spanish/German/French diacritics (á, é, ö, ü, ß, à, etc.) are preserved accurately.
 */
export function normalizeWords(text) {
  return String(text || "")
    .replace(/\[[^\]]*\]|\([^)]*\)/g, " ")
    .toLowerCase()
    .replace(/\byou['’]re\b/g, "you are")
    .replace(/\bi['’]d\b/g, "i would")
    .replace(/\bwanna\b/g, "want to")
    .replace(/90-page/g, "90 page")
    .replace(/[^\p{L}\p{N}\s]/gu, " ")
    .replace(/\s+/g, " ")
    .trim()
    .split(" ")
    .filter(Boolean);
}

export function computeWer(referenceText, hypothesisText) {
  const ref = normalizeWords(referenceText);
  const hyp = normalizeWords(hypothesisText);
  const dp = Array.from({ length: ref.length + 1 }, () => new Array(hyp.length + 1).fill(0));

  for (let i = 0; i <= ref.length; i++) dp[i][0] = i;
  for (let j = 0; j <= hyp.length; j++) dp[0][j] = j;

  for (let i = 1; i <= ref.length; i++) {
    for (let j = 1; j <= hyp.length; j++) {
      const cost = ref[i - 1] === hyp[j - 1] ? 0 : 1;
      dp[i][j] = Math.min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost);
    }
  }

  const edits = dp[ref.length][hyp.length];
  return {
    edits,
    refWords: ref.length,
    hypWords: hyp.length,
    werPct: Number(((edits / Math.max(1, ref.length)) * 100).toFixed(1)),
  };
}

export function summarizeRuns(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  const median =
    sorted.length % 2 === 1
      ? sorted[mid]
      : Number(((sorted[mid - 1] + sorted[mid]) / 2).toFixed(2));
  const min = sorted[0];
  const max = sorted[sorted.length - 1];
  const mean = Number((sorted.reduce((a, b) => a + b, 0) / sorted.length).toFixed(2));
  return { runs: values, median, mean, min, max };
}
