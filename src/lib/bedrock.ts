import "dotenv/config";
import {
  BedrockRuntimeClient,
  InvokeModelCommand,
  ConverseCommand,
} from "@aws-sdk/client-bedrock-runtime";

export const EMBED_MODEL = "amazon.titan-embed-text-v2:0";

const client = new BedrockRuntimeClient({
  region: process.env.AWS_REGION ?? "us-east-1",
});

async function withRetry<T>(fn: () => Promise<T>, tries = 5): Promise<T> {
  for (let i = 0; ; i++) {
    try {
      return await fn();
    } catch (e: any) {
      if (e?.name !== "ThrottlingException" || i >= tries) throw e;
      await new Promise((r) => setTimeout(r, 500 * 2 ** i)); // back off, then retry
    }
  }
}

/** Text in, vector out. Titan V2 supports 1024 (default), 512 or 256 dimensions. */
export async function embed(text: string, dimensions = 1024): Promise<number[]> {
  const res = await withRetry(() =>
    client.send(
      new InvokeModelCommand({
        modelId: EMBED_MODEL,
        contentType: "application/json",
        accept: "application/json",
        body: JSON.stringify({ inputText: text, dimensions, normalize: true }),
      })
    )
  );
  const json = JSON.parse(new TextDecoder().decode(res.body));
  return json.embedding as number[];
}

/** Generation through the Converse API (same code works for Claude, Nova, Llama...). */
export async function generate(system: string, prompt: string, maxTokens = 600): Promise<string> {
  const res = await withRetry(() =>
    client.send(
      new ConverseCommand({
        modelId: process.env.GEN_MODEL_ID!,
        system: [{ text: system }],
        messages: [{ role: "user", content: [{ text: prompt }] }],
        inferenceConfig: { maxTokens, temperature: 0.2 },
      })
    )
  );
  const block = res.output?.message?.content?.[0];
  return block && "text" in block && block.text ? block.text : "";
}

/** Used only by the Lab 1 stretch goal: a second embedding model that ALSO returns 1024 numbers. */
export async function embedCohere(text: string): Promise<number[]> {
  const res = await withRetry(() =>
    client.send(
      new InvokeModelCommand({
        modelId: "cohere.embed-english-v3",
        contentType: "application/json",
        accept: "application/json",
        body: JSON.stringify({ texts: [text], input_type: "search_document" }),
      })
    )
  );
  return JSON.parse(new TextDecoder().decode(res.body)).embeddings[0] as number[];
}
