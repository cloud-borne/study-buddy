import { embed, generate } from "./lib/bedrock.js";

const v = await embed("hello world", 256);
console.log("embedding length:", v.length); // expect 256

const text = await generate("You are terse.", "Say hi in five words.");
console.log("model says:", text);
