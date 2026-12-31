import { embed, embedCohere } from "./lib/bedrock.js";
import { cosine, norm } from "./lib/math.js";

const sampleSentences = [
  "Temperature controls how random the model's output is.", // 0
  "Make the answers more creative by raising the sampling randomness.", // 1
  "Top-p keeps the smallest set of tokens whose probabilities add up to p.", // 2
  "RAG retrieves passages and adds them to the prompt.", // 3
  "The model looks up relevant documents before it answers.", // 4
  "Fine-tuning changes the model's weights using examples.", // 5
  "Trainium is an AWS chip for training models.", // 6
  "My cat sleeps on the sofa all afternoon.", // 7
];

/**
 * Finds the highest-cosine-similarity sentence for every vector.
 * Each vector is compared with every other vector, never with itself.
 */
const findNearestNeighbors = (vectors: number[][]) =>
  vectors.map((sourceVector, sourceIndex) =>
    vectors
      .map((candidateVector, candidateIndex) => ({
        index: candidateIndex,
        score: cosine(sourceVector, candidateVector)
      }))
      .filter((candidate) => candidate.index !== sourceIndex)
      .sort((left, right) => right.score - left.score)[0]
  );

// 1.1 What does a vector look like?
// Generate one numeric embedding for each sentence using 1024 dimensions.
// With Titan's normalize option enabled, each vector should already have a unit length.
const titanVectors1024 = await Promise.all(
  sampleSentences.map((sentence) => embed(sentence, 1024))
);
console.log(
  "length:",
  titanVectors1024[0].length,
  "| first 5 numbers:",
  titanVectors1024[0].slice(0, 5).map((number) => +number.toFixed(4))
);
console.log(
  "norm:",
  norm(titanVectors1024[0]).toFixed(4),
  "(normalize: true)"
);

// 1.2 Similarity matrix and nearest neighbours
// Cosine similarity measures the angle between vectors: values near 1 are similar,
// while values near 0 are unrelated.
console.table(
  titanVectors1024.map((sourceVector) =>
    Object.fromEntries(
      titanVectors1024.map((candidateVector, candidateIndex) => [
        candidateIndex,
        +cosine(sourceVector, candidateVector).toFixed(2),
      ])
    )
  )
);

findNearestNeighbors(titanVectors1024).forEach(
  (nearestNeighbor, sourceIndex) =>
    console.log(
      `${sourceIndex} -> ${nearestNeighbor.index} (${nearestNeighbor.score.toFixed(2)})  ${sampleSentences[sourceIndex].slice(0, 45)}`
    )
);

// 1.3 Dimensions: do 256 numbers find the same neighbours?
// Re-embed the same sentences at a lower dimension and compare nearest neighbors.
const titanVectors256 = await Promise.all(
  sampleSentences.map((sentence) => embed(sentence, 256))
);
const neighborsAt1024Dimensions = findNearestNeighbors(titanVectors1024).map(
  (nearestNeighbor) => nearestNeighbor.index
);
const neighborsAt256Dimensions = findNearestNeighbors(titanVectors256).map(
  (nearestNeighbor) => nearestNeighbor.index
);
const matchingNeighborCount = neighborsAt1024Dimensions.filter(
  (neighborAt1024, sentenceIndex) =>
    neighborAt1024 === neighborsAt256Dimensions[sentenceIndex]
).length;

console.log(
  "same nearest neighbour at 256 dims:",
  matchingNeighborCount,
  "of",
  sampleSentences.length
);
console.log(
  "bytes per vector (float32): 1024 dims =",
  1024 * 4,
  "| 256 dims =",
  256 * 4
);

// 1.4 Meaning vs keywords
// Keyword matching uses only words of at least four letters. It provides a simple
// lexical baseline for comparison with semantic similarity from embeddings.
const extractKeywords = (text: string) =>
  new Set(text.toLowerCase().match(/[a-z]{4,}/g) ?? []);
const countSharedKeywords = (leftText: string, rightText: string) =>
  [...extractKeywords(leftText)].filter((word) =>
    extractKeywords(rightText).has(word)
  ).length;

const searchQuery = "make the answers more random";
const queryVector1024 = await embed(searchQuery, 1024);
const rankedSentences = sampleSentences
  .map((sentence, sentenceIndex) => ({
    index: sentenceIndex,
    vector: +cosine(
      queryVector1024,
      titanVectors1024[sentenceIndex]
    ).toFixed(2),
    keyword: countSharedKeywords(searchQuery, sentence),
  }))
  .sort((left, right) => right.vector - left.vector);

console.log(`\nQuery: "${searchQuery}"`);
console.table(rankedSentences);

// 1.5 The dimension rule: a 256-number query against 1024-number documents
// Cosine similarity requires vectors with the same dimensions, so this should fail.
try {
  const queryVector256 = await embed(searchQuery, 256);
  cosine(queryVector256, titanVectors1024[0]);
} catch (error: unknown) {
  const errorMessage =
    error instanceof Error ? error.message : String(error);
  console.log("\nExpected error:", errorMessage);
}

// 1.6 STRETCH: the quiet failure. Cohere Embed v3 also returns 1024 numbers.
// Matching dimensions alone does not mean vectors share an embedding space.
// Titan and Cohere vectors may both contain 1024 numbers but are trained differently.
if (process.argv.includes("--cohere")) {
  const cohereVectors1024 = await Promise.all(
    sampleSentences.map((sentence) => embedCohere(sentence))
  );

  console.log(
    "Cohere length:",
    cohereVectors1024[0].length,
    "(same size as Titan, different space)"
  );
  console.log(
    "Titan vs Titan, same sentence:",
    cosine(titanVectors1024[0], titanVectors1024[0]).toFixed(2)
  );
  console.log(
    "Titan vs Cohere, same sentence:",
    cosine(titanVectors1024[0], cohereVectors1024[0]).toFixed(2)
  );

  // Keep sentence 0 from Titan and use Cohere vectors for the remaining documents
  // to demonstrate that mixing embedding spaces can produce misleading results.
  const mixedEmbeddingVectors = titanVectors1024.map(
    (titanVector, sentenceIndex) =>
      sentenceIndex === 0 ? titanVector : cohereVectors1024[sentenceIndex]
  );
  const mixedNeighbors = findNearestNeighbors(mixedEmbeddingVectors);

  console.log(
    "neighbour of sentence 0 when documents come from the other model:",
    mixedNeighbors[0].index,
    "(expected 1)"
  );
}
