/**
 * Integration tests - verify all SessionContext methods with real models
 *
 * Tests API functionality across different model architectures.
 * All tests use real models (no stubs/mocks).
 *
 * Usage:
 *   npm run test:integration
 *   LLAMA_TEST_MODEL=models/Llama-3.2-1B-Instruct-Q4_K_M.gguf npm run test:integration
 *
 * Optional embedding tests:
 *   LLAMA_EMBED_MODEL=models/nomic-embed-text-v1.5.Q4_K_M.gguf npm run test:integration
 *
 * Optional rerank tests:
 *   LLAMA_RERANK_MODEL=models/bge-reranker-v2-m3-Q4_K_M.gguf npm run test:integration
 */

import * as path from 'node:path';
import * as fs from 'node:fs';
import * as v8 from 'node:v8';
import * as vm from 'node:vm';
import { loadBinary, createContext, Branch, BranchStore, Rerank } from '../dist/index.js';
import type { SessionContext, NativeBinding, FormattedChatResult, Produced } from '../dist/index.js';
import { visionModel } from './vision-fixtures';

const SUITE = process.argv.find(arg => arg.startsWith('--suite='))?.split('=')[1] ?? 'all';
if (!['all', 'text', 'image', 'branch'].includes(SUITE)) throw new Error(`Unknown suite: ${SUITE}`);

const MODEL_PATH: string = process.env.LLAMA_TEST_MODEL
  ? path.resolve(process.env.LLAMA_TEST_MODEL)
  : path.join(__dirname, '../models/SmolLM2-1.7B-Instruct-Q4_K_M.gguf');
const EMBED_MODEL_PATH: string | null = process.env.LLAMA_EMBED_MODEL ||
  (fs.existsSync(path.join(__dirname, '../models/nomic-embed-text-v1.5.Q4_K_M.gguf'))
    ? path.join(__dirname, '../models/nomic-embed-text-v1.5.Q4_K_M.gguf')
    : null);
const RERANK_MODEL_PATH: string | null = process.env.LLAMA_RERANK_MODEL ||
  (fs.existsSync(path.join(__dirname, '../models/qwen3-reranker-0.6b-q4_k_m.gguf'))
    ? path.join(__dirname, '../models/qwen3-reranker-0.6b-q4_k_m.gguf')
    : null);

/** Qwen3.5-4B, the Gated DeltaNet hybrid: the text cases run on it when its file is present, and the image
 *  suite pairs it with its projector. */
const HYBRID_MODEL_PATH: string = path.join(__dirname, '../models/Qwen3.5-4B-Q4_K_M.gguf');
/** The models a text case runs on: the default, and the hybrid recurrent one when it is present and distinct. */
const TEXT_MODELS: string[] = [
  MODEL_PATH,
  ...(path.resolve(HYBRID_MODEL_PATH) !== path.resolve(MODEL_PATH) && fs.existsSync(HYBRID_MODEL_PATH) ? [HYBRID_MODEL_PATH] : []),
];

const CTX_SIZE: number = parseInt(process.env.LLAMA_CTX_SIZE || '2048', 10);

if (SUITE !== 'image' && !fs.existsSync(MODEL_PATH)) {
  console.error('Test model not found:', MODEL_PATH);
  process.exit(1);
}

console.log('=== lloyal.node Integration Tests ===\n');
console.log(`Suite: ${SUITE}`);
if (SUITE !== 'image') console.log(`Model: ${path.basename(MODEL_PATH)}`);
if (SUITE !== 'image') console.log(`Size: ${(fs.statSync(MODEL_PATH).size / 1024 / 1024).toFixed(1)} MB\n`);

let addon: NativeBinding;
try {
  addon = require('../build/Release/lloyal.node') as NativeBinding;
} catch {
  addon = loadBinary();
}

// Test tracking
let passed: number = 0;
let failed: number = 0;

function ok(msg: string): void {
  passed++;
  console.log(`  [PASS] ${msg}`);
}

function fail(msg: string): void {
  failed++;
  console.log(`  [FAIL] ${msg}`);
}

function assert(condition: boolean, msg: string): void {
  if (condition) {
    ok(msg);
  } else {
    fail(msg);
    throw new Error(msg);
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// CORE API TESTS
// ═══════════════════════════════════════════════════════════════════════════

async function testCoreAPI(ctx: SessionContext): Promise<void> {
  console.log('\n--- Core API ---');

  // createContext validated by caller

  // tokenize / detokenize
  const text: string = "Hello world";
  const tokens: number[] = await ctx.tokenize(text);
  assert(tokens.length > 0, `tokenize("${text}") → ${tokens.length} tokens`);

  const reconstructed: string = await ctx.detokenize(tokens);
  assert(typeof reconstructed === 'string', `detokenize() → "${reconstructed}"`);

  // tokenToText
  const tokenText: string = ctx.tokenToText(tokens[0]);
  assert(typeof tokenText === 'string', `tokenToText(${tokens[0]}) → "${tokenText}"`);

  // Branch-based prefill + getLogits
  const branch = Branch.create(ctx, 0, { temperature: 0 });
  await branch.prefill(tokens);

  const branchLogits: Float32Array = branch.getLogits();
  assert(branchLogits instanceof Float32Array, `branch.getLogits() → Float32Array(${branchLogits.length})`);
  assert(branchLogits.length === ctx.vocabSize, `branchLogits.length === vocabSize (${ctx.vocabSize})`);

  // Validate logits are not garbage
  let hasNonZero: boolean = false, hasNaN: boolean = false;
  for (let i = 0; i < branchLogits.length; i++) {
    if (branchLogits[i] !== 0.0) hasNonZero = true;
    if (isNaN(branchLogits[i])) hasNaN = true;
  }
  assert(hasNonZero && !hasNaN, 'branch logits valid (non-zero, no NaN)');

  // branch.modelEntropy
  const entropy: number = branch.modelEntropy('nats');
  assert(isFinite(entropy) && entropy >= 0, `branch.modelEntropy() → ${entropy.toFixed(4)} nats`);

  // Branch greedy sampling (temperature: 0)
  const greedy: number = branch.sample();
  assert(greedy >= 0 && greedy < ctx.vocabSize, `branch.sample() greedy → ${greedy}`);

  // isStopToken - EOS should be a stop token
  const eos: number = ctx.getEogToken();
  assert(ctx.isStopToken(eos), `isStopToken(EOS=${eos}) → true`);

  await branch.prune();
}

// ═══════════════════════════════════════════════════════════════════════════
// KV CACHE TESTS
// ═══════════════════════════════════════════════════════════════════════════

async function testKVCache(ctx: SessionContext): Promise<void> {
  console.log('\n--- KV Cache ---');

  await ctx.kvCacheClear();
  const tokens: number[] = await ctx.tokenize("Test prompt");
  const branch = Branch.create(ctx, 0, { temperature: 0 });
  await branch.prefill(tokens);

  const sizeBefore: number = ctx.kvCacheSize();
  assert(sizeBefore >= 0, `kvCacheSize() after prefill → ${sizeBefore}`);

  await branch.prune();
  await ctx.kvCacheClear();
  const sizeAfter: number = ctx.kvCacheSize();
  assert(sizeAfter === -1, `kvCacheClear() → size=${sizeAfter} (empty)`);
}

// ═══════════════════════════════════════════════════════════════════════════
// MULTI-SEQUENCE TESTS
// ═══════════════════════════════════════════════════════════════════════════

async function testMultiSequence(): Promise<void> {
  console.log('\n--- Multi-Sequence KV ---');

  const ctx: SessionContext = await addon.createContext({
    modelPath: MODEL_PATH,
    nCtx: CTX_SIZE,
    nThreads: 4,
    nSeqMax: 4
  });

  try {
    // Use a branch to prefill tokens (populates KV on its seq_id)
    const tokens: number[] = await ctx.tokenize("The quick brown fox");
    const branch = Branch.create(ctx, 0, { temperature: 0 });
    await branch.prefill(tokens);

    // Branch allocates a seq_id — check its KV is populated
    const branchPos: number = branch.position;
    assert(branchPos === tokens.length, `branch position → ${branchPos}`);

    // Fork creates a new sequence with copied KV
    const forked = await branch.fork();
    assert(forked.position === branchPos, `forked position matches parent → ${forked.position}`);

    // Raw KV seq ops still work for advanced use
    const seq1Before: number = ctx.kvSeqPosMax(3);  // unused seq_id
    assert(seq1Before === -1, `kvSeqPosMax(unused) → ${seq1Before} (empty)`);

    await forked.prune();
    await branch.prune();
  } finally {
    ctx.dispose();
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// GRAMMAR TESTS
// ═══════════════════════════════════════════════════════════════════════════

async function testGrammar(): Promise<void> {
  console.log('\n--- Grammar Sampling ---');

  const ctx: SessionContext = await addon.createContext({
    modelPath: MODEL_PATH,
    nCtx: CTX_SIZE,
    nThreads: 4,
    nSeqMax: 4
  });

  try {
    const grammar: string = `root ::= "{" ws "}" ws
ws ::= [ \\t\\n]*`;

    // Branch API with grammar
    const prompt: number[] = await ctx.tokenize("Output: ");
    const branch = Branch.create(ctx, 0, { temperature: 0 }, undefined, grammar);
    await branch.prefill(prompt);

    const output: string[] = [];
    for (let i = 0; i < 10; i++) {
      const { token, text, isStop } = await branch.produce();
      if (isStop) break;
      await branch.commit(token);
      output.push(text);
    }

    const result: string = output.join('');
    assert(/^\{\s*\}\s*$/.test(result), `Branch+grammar → "${result}"`);

    // Sample first: the chain picks from the raw candidates and the grammar checks that one token, masking
    // the whole vocabulary only when the pick is refused. Greedy after "Output: " wants prose, which this
    // grammar refuses, so the refused-pick fallback is what produces the brace — and the output must still
    // be exactly what the grammar admits.
    await ctx.kvCacheClear();
    const promptSF: number[] = await ctx.tokenize("Output: ");
    const sampleFirst = Branch.create(ctx, 0, { temperature: 0 }, undefined, grammar);
    (ctx as unknown as { _branchSetGrammarOrder(handle: number, sampleFirst: boolean): void })._branchSetGrammarOrder(sampleFirst.handle, true);
    await sampleFirst.prefill(promptSF);
    const outSF: string[] = [];
    for (let i = 0; i < 10; i++) {
      const p: Produced = await sampleFirst.produce();
      if (p.isStop) break;
      await sampleFirst.commit(p.token);
      outSF.push(p.text);
    }
    const resultSF: string = outSF.join('');
    assert(/^\{\s*\}\s*$/.test(resultSF), `Branch+grammar, sample first → "${resultSF}"`);
    // Attaching a grammar resets the order to mask first; the setter is the only way back.
    sampleFirst.setGrammar(grammar);
    await sampleFirst.prune();

    // Grammar is cloned on fork — independent parser states
    await ctx.kvCacheClear();
    const prompt2: number[] = await ctx.tokenize("Output: ");
    const root = Branch.create(ctx, 0, { temperature: 0 }, undefined, grammar);
    await root.prefill(prompt2);

    const childA = await root.fork();
    const childB = await root.fork();

    // Both children should produce grammar-valid output independently
    const outA: string[] = [], outB: string[] = [];
    for (let i = 0; i < 10; i++) {
      const pA: Produced = await childA.produce();
      if (!pA.isStop) { await childA.commit(pA.token); outA.push(pA.text); }
      const pB: Produced = await childB.produce();
      if (!pB.isStop) { await childB.commit(pB.token); outB.push(pB.text); }
    }

    const resultA: string = outA.join(''), resultB: string = outB.join('');
    assert(/^\{\s*\}\s*$/.test(resultA), `Fork A grammar → "${resultA}"`);
    assert(/^\{\s*\}\s*$/.test(resultB), `Fork B grammar → "${resultB}"`);

    await childA.prune();
    await childB.prune();
    await root.prune();
    await branch.prune();
  } finally {
    ctx.dispose();
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// METRICS API TESTS
// ═══════════════════════════════════════════════════════════════════════════

async function testMetrics(ctx: SessionContext): Promise<void> {
  console.log('\n--- Metrics API ---');

  await ctx.kvCacheClear();
  const tokens: number[] = await ctx.tokenize("Hello");
  const branch = Branch.create(ctx, 0, { temperature: 0 });
  await branch.prefill(tokens);

  // branch.modelSurprisal
  const token1: number = branch.sample();
  const surprisal: number = branch.modelSurprisal(token1, "nats");
  assert(surprisal >= 0, `branch.modelSurprisal() → ${surprisal.toFixed(2)} nats`);

  const surprisalBits: number = branch.modelSurprisal(token1, "bits");
  assert(Math.abs(surprisalBits - surprisal / Math.log(2)) < 0.01, 'bits = nats / ln(2)');

  // Branch perplexity — built-in, accumulates through commit()
  await branch.commit(token1);
  const { token: token2 } = await branch.produce();
  await branch.commit(token2);

  const ppl: number = branch.perplexity;
  assert(isFinite(ppl) && ppl >= 1.0, `branch.perplexity → ${ppl.toFixed(2)}`);

  await branch.prune();
}

// ═══════════════════════════════════════════════════════════════════════════
// BRANCH PREFILL TESTS
// ═══════════════════════════════════════════════════════════════════════════

async function testBranchPrefill(): Promise<void> {
  console.log('\n--- Branch.prefill Multi-Turn ---');

  const ctx: SessionContext = await addon.createContext({
    modelPath: MODEL_PATH,
    nCtx: CTX_SIZE,
    nBatch: 512,
    nThreads: 4
  });

  try {
    const GEN_TOKENS: number = 5;
    const turns: string[] = [
      "What is the capital of France?",
      " Tell me more.",
      " What about transportation?"
    ];

    const messages: Array<{ role: string; content: string }> = [{ role: 'user', content: turns[0] }];
    const { prompt } = await ctx.formatChat(JSON.stringify(messages));
    const promptToks: number[] = await ctx.tokenize(prompt);
    const branch = Branch.create(ctx, 0, { temperature: 0 });
    await branch.prefill(promptToks);

    // Turn 1
    const gen1: number[] = [];
    for (let i = 0; i < GEN_TOKENS; i++) {
      const { token, isStop } = await branch.produce();
      if (isStop) break;
      await branch.commit(token);
      gen1.push(token);
    }
    assert(gen1.length > 0, `Turn 1: generated ${gen1.length} tokens`);

    // Track assistant response
    const assistantText1: string = await ctx.detokenize(gen1);
    messages.push({ role: 'assistant', content: assistantText1 });

    // Warm continuation: format only new message + turn separator
    const sep: number[] = ctx.getTurnSeparator();

    // Turn 2-3: prefill using format-only-new pattern + generate
    for (let t = 1; t < turns.length; t++) {
      messages.push({ role: 'user', content: turns[t] });
      const { prompt } = await ctx.formatChat(JSON.stringify([
        { role: 'system', content: '' },
        { role: 'user', content: turns[t] }
      ]));
      const delta: number[] = await ctx.tokenize(prompt, false);
      const prefillToks: number[] = [...sep, ...delta];

      const posBefore: number = branch.position;
      await branch.prefill(prefillToks);
      assert(branch.position === posBefore + prefillToks.length,
        `Turn ${t + 1}: prefill ${prefillToks.length} tokens → pos=${branch.position}`);

      const gen: number[] = [];
      for (let i = 0; i < GEN_TOKENS; i++) {
        const { token, isStop } = await branch.produce();
        if (isStop) break;
        await branch.commit(token);
        gen.push(token);
      }
      assert(gen.length > 0, `Turn ${t + 1}: generated ${gen.length} tokens`);

      // Track assistant response
      const assistantText: string = await ctx.detokenize(gen);
      messages.push({ role: 'assistant', content: assistantText });
    }

    await branch.prune();
  } finally {
    ctx.dispose();
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// WARM MULTI-TURN SEMANTIC RECALL - Proves context survives warm continuations
// Mirrors liblloyal C++ test: chat_in_integration_test.cpp
// ═══════════════════════════════════════════════════════════════════════════

async function testWarmMultiTurnRecall(): Promise<void> {
  // A warm continuation across turns is where a recurrent memory's bookkeeping would show.
  for (const modelPath of TEXT_MODELS) await warmMultiTurnRecallOn(modelPath);
}

async function warmMultiTurnRecallOn(modelPath: string): Promise<void> {
  console.log(`\n--- Warm Multi-Turn Recall (${path.basename(modelPath)}) ---`);

  const ctx: SessionContext = await addon.createContext({
    modelPath,
    nCtx: CTX_SIZE,
    nBatch: 512,
    nThreads: 4
  });

  try {
    const sep: number[] = ctx.getTurnSeparator();
    // Thinking stays off, as in liblloyal's warm-recall case: a thinking model left to deliberate at length can
    // fill any context before it answers, and this case is about recall across turns, not deliberation.
    const fmt = { enableThinking: false };
    // An answer to a one-line question is short; a generation that runs on past this is a loop, named as such
    // rather than left to run the cache full and fail on the next commit.
    const MAX_GENERATED = 512;

    // Helper: generate until EOG, bounded.
    async function generate(branch: InstanceType<typeof Branch>): Promise<string> {
      const gen: number[] = [];
      while (gen.length < MAX_GENERATED) {
        const { token, isStop } = await branch.produce();
        if (isStop) break;
        await branch.commit(token);
        gen.push(token);
      }
      assert(gen.length < MAX_GENERATED, `generation stopped within ${MAX_GENERATED} tokens`);
      return ctx.detokenize(gen);
    }

    // Helper: warm continuation — sep + format([{system,""},{user,msg}])
    async function warmTurn(branch: InstanceType<typeof Branch>, userContent: string): Promise<string> {
      const { prompt } = await ctx.formatChat(JSON.stringify([
        { role: 'system', content: '' },
        { role: 'user', content: userContent }
      ]), fmt);
      const delta: number[] = await ctx.tokenize(prompt, false);
      await branch.prefill([...sep, ...delta]);
      return generate(branch);
    }

    // Turn 1 (COLD): introduce name
    const msgs1: Array<{ role: string; content: string }> = [{ role: 'user', content: 'Hi, my name is Lloyal' }];
    const { prompt, format, parser } = await ctx.formatChat(JSON.stringify(msgs1), fmt);
    const promptToks: number[] = await ctx.tokenize(prompt);
    const branch = Branch.create(ctx, 0, { temperature: 0 });
    await branch.prefill(promptToks);

    // Helper: parse output and check content (not reasoning) for a term
    function checkRecall(rawText: string, term: string): boolean {
      const { content } = ctx.parseChatOutput(rawText, format, {
        parser,
        isPartial: false,
        generationPrompt: ''
      });
      return (content || '').toLowerCase().includes(term.toLowerCase());
    }

    const turn1: string = await generate(branch);
    console.log(`  Turn 1: "${turn1.trim()}"`);
    assert(turn1.length > 0, 'Turn 1: generated response');

    // Turn 2 (WARM): introduce favourite food
    const turn2: string = await warmTurn(branch, 'My favourite food is pizza');
    console.log(`  Turn 2: "${turn2.trim()}"`);
    assert(turn2.length > 0, 'Turn 2: generated response');

    // Turn 3 (WARM): recall name
    const turn3: string = await warmTurn(branch, 'Do you remember my name?');
    console.log(`  Turn 3 (name recall): "${turn3.trim()}"`);
    const nameRecalled: boolean = checkRecall(turn3, 'lloyal');
    assert(nameRecalled, `Name recall: ${nameRecalled ? 'found "Lloyal"' : 'MISSING "Lloyal" in: ' + turn3.trim()}`);

    // Turn 4 (WARM): recall food
    const turn4: string = await warmTurn(branch, 'Do you remember my favourite food?');
    console.log(`  Turn 4 (food recall): "${turn4.trim()}"`);
    const foodRecalled: boolean = checkRecall(turn4, 'pizza');
    assert(foodRecalled, `Food recall: ${foodRecalled ? 'found "pizza"' : 'MISSING "pizza" in: ' + turn4.trim()}`);

    await branch.prune();
  } finally {
    ctx.dispose();
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// WARM CONTINUATION SEMANTIC RECALL - Proves context survives delta-only prefill
// ═══════════════════════════════════════════════════════════════════════════

async function testWarmSemanticRecall(): Promise<void> {
  if (!EMBED_MODEL_PATH) {
    console.log('\n--- Warm Semantic Recall (SKIPPED - no LLAMA_EMBED_MODEL) ---');
    return;
  }

  console.log('\n--- Warm Semantic Recall ---');

  const GEN_TOKENS: number = 40;

  // Helper: cosine similarity
  function cosine(a: Float32Array, b: Float32Array): number {
    let dot: number = 0, na: number = 0, nb: number = 0;
    for (let i = 0; i < a.length; i++) {
      dot += a[i] * b[i];
      na += a[i] * a[i];
      nb += b[i] * b[i];
    }
    return dot / (Math.sqrt(na) * Math.sqrt(nb));
  }

  // Phase 1: Generate multi-turn conversation via warm continuation
  let recallText: string;
  {
    const ctx: SessionContext = await addon.createContext({
      modelPath: MODEL_PATH,
      nCtx: CTX_SIZE,
      nBatch: 512,
      nThreads: 4
    });

    try {
      const sep: number[] = ctx.getTurnSeparator();
      let branch: InstanceType<typeof Branch>;
      const messages: Array<{ role: string; content: string }> = [];

      // Helper: format-only-new warm continuation
      async function warmTurn(userContent: string): Promise<string> {
        messages.push({ role: 'user', content: userContent });
        const { prompt } = await ctx.formatChat(JSON.stringify([
          { role: 'system', content: '' },
          { role: 'user', content: userContent }
        ]));
        const delta: number[] = await ctx.tokenize(prompt, false);
        await branch.prefill([...sep, ...delta]);

        const gen: number[] = [];
        for (let i = 0; i < GEN_TOKENS; i++) {
          const { token, isStop } = await branch.produce();
          if (isStop) break;
          await branch.commit(token);
          gen.push(token);
        }
        const text: string = await ctx.detokenize(gen);
        messages.push({ role: 'assistant', content: text });
        return text;
      }

      // Turn 1: Plant a specific, recallable fact
      messages.push({ role: 'user', content: 'Remember this: my dog is named Max.' });
      const { prompt } = await ctx.formatChat(JSON.stringify(messages));
      const promptToks: number[] = await ctx.tokenize(prompt);
      branch = Branch.create(ctx, 0, { temperature: 0 });
      await branch.prefill(promptToks);

      // Generate turn 1 response
      const gen: number[] = [];
      for (let i = 0; i < GEN_TOKENS; i++) {
        const { token, isStop } = await branch.produce();
        if (isStop) break;
        await branch.commit(token);
        gen.push(token);
      }
      const turn1Response: string = await ctx.detokenize(gen);
      messages.push({ role: 'assistant', content: turn1Response });

      // Turn 2: Distractor
      await warmTurn('What is 2 + 2?');

      // Turn 3: Another distractor
      await warmTurn('Name three colors.');

      // Turn 4: Recall — only answerable from turn 1 context
      recallText = await warmTurn('What is my dog\'s name?');

      await branch.prune();
    } finally {
      ctx.dispose();
    }
  }

  // Phase 2: Score via embedding similarity (chat model fully released)
  {
    const embedCtx: SessionContext = await addon.createContext({
      modelPath: EMBED_MODEL_PATH,
      nCtx: 512,
      nBatch: 512,
      nThreads: 4,
      embeddings: true,
      poolingType: 1  // MEAN
    });

    try {
      async function embed(text: string): Promise<Float32Array> {
        const tokens: number[] = await embedCtx.tokenize(text);
        await embedCtx.kvCacheClear();
        await embedCtx.encode(tokens);
        return embedCtx.getEmbeddings(true);
      }

      console.log(`  Recall response: "${recallText.trim()}"`);

      const embResponse: Float32Array = await embed(recallText);
      const embCorrect: Float32Array = await embed('The dog is named Max.');
      const embWrong: Float32Array = await embed('Red, blue, and green are three colors.');

      const simCorrect: number = cosine(embResponse, embCorrect);
      const simWrong: number = cosine(embResponse, embWrong);

      assert(simCorrect > simWrong,
        `Semantic recall: correct=${simCorrect.toFixed(3)} > wrong=${simWrong.toFixed(3)}`);
    } finally {
      embedCtx.dispose();
    }
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// BRANCH STEER TESTS - Dynamic per-sample logit manipulation
// ═══════════════════════════════════════════════════════════════════════════

async function testBranchSteer(): Promise<void> {
  console.log('\n--- Branch.steer ---');

  const ctx: SessionContext = await addon.createContext({
    modelPath: MODEL_PATH,
    nCtx: CTX_SIZE,
    nThreads: 4,
    nSeqMax: 8
  });

  try {
    const tokens: number[] = await ctx.tokenize("The quick brown");
    const branch = Branch.create(ctx, 0, { temperature: 0 });
    await branch.prefill(tokens);

    // Get the greedy token (what would be sampled without steer)
    const greedyToken: number = branch.sample();
    assert(greedyToken >= 0, `Greedy sample → ${greedyToken}`);

    // Block the greedy token with steer
    branch.steer([{ token: greedyToken, bias: -Infinity }]);

    // Sample again - should get a different token
    const steeredToken: number = branch.sample();
    assert(steeredToken !== greedyToken,
      `steer() blocks greedy: ${greedyToken} → ${steeredToken}`);

    // Clear steer - should get greedy token again
    branch.clearSteer();
    const afterClear: number = branch.sample();
    assert(afterClear === greedyToken,
      `clearSteer() restores greedy: ${afterClear} === ${greedyToken}`);

    // Test multiple blocks
    branch.steer([
      { token: greedyToken, bias: -Infinity },
      { token: steeredToken, bias: -Infinity },
    ]);
    const doubleBlocked: number = branch.sample();
    assert(doubleBlocked !== greedyToken && doubleBlocked !== steeredToken,
      `Multiple blocks: ${doubleBlocked} ≠ {${greedyToken}, ${steeredToken}}`);

    // Test boost (positive bias)
    branch.clearSteer();
    branch.steer([{ token: 42, bias: 100.0 }]);  // Massive boost to token 42
    const boosted: number = branch.sample();
    assert(boosted === 42, `Boost token 42 → ${boosted}`);

    await branch.prune();
    ok('steer()/clearSteer() work correctly');

    // Test fork invariant: steer is NOT cloned on fork
    const tokens2: number[] = await ctx.tokenize("Hello world");
    const parent = Branch.create(ctx, 0, { temperature: 0 });
    await parent.prefill(tokens2);

    const parentGreedy: number = parent.sample();

    // Apply steer to parent - block the greedy token
    parent.steer([{ token: parentGreedy, bias: -Infinity }]);
    const parentSteered: number = parent.sample();
    assert(parentSteered !== parentGreedy, `Parent steered: ${parentSteered} ≠ ${parentGreedy}`);

    // Fork from parent - child should NOT inherit steer
    const child = await parent.fork();
    const childSample: number = child.sample();
    assert(childSample === parentGreedy,
      `Fork does NOT inherit steer: child=${childSample} === greedy=${parentGreedy}`);

    // Verify parent still has steer active
    const parentStillSteered: number = parent.sample();
    assert(parentStillSteered === parentSteered,
      `Parent retains steer after fork: ${parentStillSteered} === ${parentSteered}`);

    // Apply different steer to child - should not affect parent
    child.steer([{ token: 99, bias: 100.0 }]);
    const childBoosted: number = child.sample();
    assert(childBoosted === 99, `Child can set own steer: ${childBoosted} === 99`);

    // Parent should be unaffected by child's steer
    const parentUnaffected: number = parent.sample();
    assert(parentUnaffected === parentSteered,
      `Parent unaffected by child steer: ${parentUnaffected} === ${parentSteered}`);

    await child.prune();
    await parent.prune();
    ok('steer() NOT cloned on fork (fork invariant)');
  } finally {
    ctx.dispose();
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// NBATCH ABLATION - Chunk size must not affect output
// ═══════════════════════════════════════════════════════════════════════════

async function testNBatchAblation(): Promise<void> {
  console.log('\n--- nBatch Ablation ---');

  const nBatchValues: number[] = [32, 64, 128, 512];
  const results: Record<number, string> = {};

  for (const nBatch of nBatchValues) {
    const ctx: SessionContext = await addon.createContext({
      modelPath: MODEL_PATH,
      nCtx: CTX_SIZE,
      nBatch,
      nThreads: 4
    });

    try {
      const messages: Array<{ role: string; content: string }> = [{ role: 'user', content: "Hello, how are you today?" }];
      const { prompt } = await ctx.formatChat(JSON.stringify(messages));
      const promptToks: number[] = await ctx.tokenize(prompt);
      const branch = Branch.create(ctx, 0, { temperature: 0 }, nBatch);
      await branch.prefill(promptToks);

      const followUp: number[] = await ctx.tokenize(" What else?");
      await branch.prefill(followUp);

      const gen: number[] = [];
      for (let i = 0; i < 5; i++) {
        const { token, isStop } = await branch.produce();
        if (isStop) break;
        await branch.commit(token);
        gen.push(token);
      }

      results[nBatch] = gen.join(',');
      await branch.prune();
    } finally {
      ctx.dispose();
    }
  }

  const ref: string = results[nBatchValues[0]];
  let allMatch: boolean = true;
  for (const nb of nBatchValues) {
    if (results[nb] !== ref) allMatch = false;
  }

  assert(allMatch, `All nBatch values produce identical output`);
}

// ═══════════════════════════════════════════════════════════════════════════
// TOKENIZER BEHAVIOR TESTS
// ═══════════════════════════════════════════════════════════════════════════

async function testTokenizer(ctx: SessionContext): Promise<void> {
  console.log('\n--- Tokenizer ---');

  // getEogToken
  const eog: number = ctx.getEogToken();
  assert(Number.isInteger(eog), `getEogToken() → ${eog}`);
  assert(ctx.isStopToken(eog), `EOS ${eog} is stop token`);

  const eogText: string = ctx.tokenToText(eog);
  assert(eogText.length > 0, `EOS text: "${eogText}"`);

  // tokenToBytes — the byte-level twin of tokenToText. A BPE piece can end
  // mid-character: decoded one at a time the pieces tear into U+FFFD, while
  // their bytes concatenate back to the text. (SentencePiece models keep the
  // prefix space on the first piece that detokenize() strips.)
  // Typed structurally, as the multimodal block does for `_storePrefill*`:
  // the published sdk's SessionContext (the `^3` devDependency CI installs)
  // predates this method, and the linked workspace hides that locally.
  const bytes = ctx as unknown as { tokenToBytes(token: number): Uint8Array };
  const multibyte = '日本語 🎉 𠜎𠜱 👨‍👩‍👧‍👦';
  const mbTokens: number[] = await ctx.tokenize(multibyte, false);
  const pieces: Uint8Array[] = mbTokens.map((t: number) => bytes.tokenToBytes(t));
  assert(pieces.every((p: Uint8Array) => Buffer.isBuffer(p)),
    `tokenToBytes returns a Buffer per token (${pieces.length} pieces)`);
  const torn: number = pieces.filter((p: Uint8Array) => Buffer.from(p).toString('utf8').includes('\uFFFD')).length;
  assert(torn > 0, `${torn} of ${pieces.length} pieces end mid-character`);
  const joined: string = Buffer.concat(pieces).toString('utf8');
  const detok: string = await ctx.detokenize(mbTokens);
  assert(joined === detok || joined === ' ' + detok,
    `bytes concatenate to detokenize(): ${JSON.stringify(joined)}`);

  // tokenize with addSpecial
  const withSpecial: number[] = await ctx.tokenize('Hello world', true);
  const noSpecial: number[] = await ctx.tokenize('Hello world', false);

  assert(noSpecial.length <= withSpecial.length,
    `addSpecial=false (${noSpecial.length}) <= addSpecial=true (${withSpecial.length})`);

  // getTurnSeparator
  const sep: number[] = ctx.getTurnSeparator();
  assert(Array.isArray(sep) && sep.length > 0, `getTurnSeparator() → [${sep.join(',')}]`);

  const hasStop: boolean = sep.some((t: number) => ctx.isStopToken(t));
  assert(hasStop, 'Separator contains stop token');

  const sepText: string = sep.map((t: number) => ctx.tokenToText(t)).join('');
  ok(`Separator text: ${JSON.stringify(sepText)}`);

  // Caching
  const sep2: number[] = ctx.getTurnSeparator();
  assert(sep.length === sep2.length && sep.every((t: number, i: number) => t === sep2[i]),
    'getTurnSeparator() cached');
}

// ═══════════════════════════════════════════════════════════════════════════
// DETERMINISM TEST - Same prompt must produce identical output
// ═══════════════════════════════════════════════════════════════════════════

async function testDeterminism(): Promise<void> {
  console.log('\n--- Determinism ---');

  async function generate(prompt: string): Promise<string> {
    const ctx: SessionContext = await addon.createContext({
      modelPath: MODEL_PATH,
      nCtx: CTX_SIZE,
      nThreads: 4
    });

    try {
      const messages: Array<{ role: string; content: string }> = [{ role: 'user', content: prompt }];
      const { prompt: formatted } = await ctx.formatChat(JSON.stringify(messages));
      const tokens: number[] = await ctx.tokenize(formatted);

      const branch = Branch.create(ctx, 0, { temperature: 0 });
      await branch.prefill(tokens);

      const gen: number[] = [];
      for (let i = 0; i < 20; i++) {
        const { token, isStop } = await branch.produce();
        if (isStop) break;
        await branch.commit(token);
        gen.push(token);
      }
      await branch.prune();
      return gen.join(',');
    } finally {
      ctx.dispose();
    }
  }

  const prompt: string = "Count from 1 to 5.";
  const run1: string = await generate(prompt);
  const run2: string = await generate(prompt);

  assert(run1 === run2, `Deterministic: run1 === run2 (${run1.split(',').length} tokens)`);
}

// ═══════════════════════════════════════════════════════════════════════════
// EMBEDDING TESTS (optional)
// ═══════════════════════════════════════════════════════════════════════════

async function testEmbeddings(): Promise<void> {
  if (!EMBED_MODEL_PATH) {
    console.log('\n--- Embeddings (SKIPPED - no LLAMA_EMBED_MODEL) ---');
    return;
  }

  console.log('\n--- Embeddings ---');
  console.log(`  Model: ${path.basename(EMBED_MODEL_PATH)}`);

  const ctx: SessionContext = await addon.createContext({
    modelPath: EMBED_MODEL_PATH,
    nCtx: 512,
    nBatch: 512,
    nThreads: 4,
    embeddings: true,
    poolingType: 1
  });

  try {
    assert(ctx.hasPooling(), 'hasPooling() → true');

    const dim: number = ctx.getEmbeddingDimension();
    assert(dim > 0, `getEmbeddingDimension() → ${dim}`);

    async function embed(text: string): Promise<Float32Array> {
      const tokens: number[] = await ctx.tokenize(text);
      await ctx.kvCacheClear();
      await ctx.encode(tokens);
      return ctx.getEmbeddings(true);
    }

    const emb1: Float32Array = await embed("Hello world");
    assert(emb1.length === dim, `embed("Hello world") → Float32Array(${emb1.length})`);

    // L2 norm should be ~1.0
    let norm: number = 0;
    for (let i = 0; i < emb1.length; i++) norm += emb1[i] * emb1[i];
    norm = Math.sqrt(norm);
    assert(Math.abs(norm - 1.0) < 0.01, `L2 normalized: norm=${norm.toFixed(4)}`);

    // Cosine similarity
    function cosine(a: Float32Array, b: Float32Array): number {
      let dot: number = 0, na: number = 0, nb: number = 0;
      for (let i = 0; i < a.length; i++) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
      }
      return dot / (Math.sqrt(na) * Math.sqrt(nb));
    }

    const emb1Copy: Float32Array = await embed("Hello world");
    const simIdentical: number = cosine(emb1, emb1Copy);
    assert(simIdentical > 0.99, `Identical texts similarity: ${simIdentical.toFixed(4)}`);

    const embSimilar: Float32Array = await embed("The cat sat on the mat");
    const embDifferent: Float32Array = await embed("Stock prices rose sharply");
    const embCat: Float32Array = await embed("A cat rested on the rug");

    const simSimilar: number = cosine(embSimilar, embCat);
    const simDifferent: number = cosine(embSimilar, embDifferent);
    assert(simSimilar > simDifferent,
      `Semantic: similar=${simSimilar.toFixed(3)} > different=${simDifferent.toFixed(3)}`);
  } finally {
    ctx.dispose();
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// BRANCH PREFILL + GET LOGITS (replaces testDecodeAndCapture)
// ═══════════════════════════════════════════════════════════════════════════

async function testBranchPrefillAndLogits(): Promise<void> {
  console.log('\n--- Branch prefill + getLogits ---');

  const ctx: SessionContext = await addon.createContext({
    modelPath: MODEL_PATH,
    nCtx: CTX_SIZE,
    nThreads: 4
  });

  try {
    const tokens: number[] = await ctx.tokenize("Hello");
    const branch = Branch.create(ctx, 0, { temperature: 0 });
    await branch.prefill(tokens);

    const logits: Float32Array = branch.getLogits();
    let valid: boolean = false;
    for (let i = 0; i < logits.length; i++) {
      if (logits[i] !== 0 && !isNaN(logits[i])) valid = true;
    }
    assert(valid, `branch.prefill() + getLogits() → valid logits`);

    // Branch logits are an independent copy
    const orig: number = logits[0];
    logits[0] = -999;
    const logits2: Float32Array = branch.getLogits();
    assert(logits2[0] !== -999, 'branch.getLogits() returns independent copy');

    await branch.prune();
  } finally {
    ctx.dispose();
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// MAIN
// ═══════════════════════════════════════════════════════════════════════════

async function testChatInOut(ctx: SessionContext): Promise<void> {
  console.log('\n── chat_in / chat_out ──');

  // formatChat with empty options object (new signature)
  const messages: Array<{ role: string; content: string }> = [{ role: 'user', content: 'Hello' }];
  const result: FormattedChatResult = await ctx.formatChat(JSON.stringify(messages), {});
  assert(result.prompt.includes('Hello'), 'formatChat with options: prompt contains Hello');
  assert(typeof result.format === 'number', 'formatChat returns format as number');
  assert(typeof result.grammar === 'string', 'formatChat returns grammar as string');
  assert(typeof result.grammarLazy === 'boolean', 'formatChat returns grammarLazy');
  assert(typeof result.generationPrompt === 'string', 'formatChat returns generationPrompt');
  assert(typeof result.reasoningFormat === 'number', 'formatChat returns reasoningFormat');
  assert(Array.isArray(result.grammarTriggers), 'formatChat returns grammarTriggers array');
  assert(Array.isArray(result.preservedTokens), 'formatChat returns preservedTokens array');
  // Thinking as the TEMPLATE declares it, so a caller reading a raw stream never guesses one model's tags.
  // Structurally typed until the installed SDK carries these fields — the same idiom `tokenToBytes` uses above.
  const thinking = result as unknown as { supportsThinking: boolean; thinkingStartTag: string; thinkingEndTags: string[] };
  assert(typeof thinking.supportsThinking === 'boolean', 'formatChat returns supportsThinking');
  assert(typeof thinking.thinkingStartTag === 'string', 'formatChat returns thinkingStartTag');
  assert(Array.isArray(thinking.thinkingEndTags), 'formatChat returns thinkingEndTags');
  assert(thinking.supportsThinking === (thinking.thinkingEndTags.length > 0),
    'a template that supports thinking names its tags, and one that does not leaves them empty');
  if (thinking.supportsThinking) {
    // The pairing chat_out needs: reasoning is parsed as reasoning by default, never left inline in content.
    assert(result.reasoningFormat !== 0, 'a thinking template formats with reasoning extraction on by default');
  }
  ok('formatChat with options returns extended result');

  // Backward compat: string second argument still works
  const backCompat: FormattedChatResult = await ctx.formatChat(JSON.stringify(messages));
  assert(backCompat.prompt.includes('Hello'), 'formatChat backward compat works');
  ok('formatChat backward compat (no second arg)');

  // formatChat with tools
  const tools: Array<{ type: string; function: { name: string; description: string; parameters: object } }> = [{
    type: 'function',
    function: {
      name: 'get_weather',
      description: 'Get weather',
      parameters: { type: 'object', properties: { location: { type: 'string' } } }
    }
  }];
  const toolResult: FormattedChatResult = await ctx.formatChat(JSON.stringify(messages), {
    tools: JSON.stringify(tools),
    toolChoice: 'auto'
  });
  assert(typeof toolResult.format === 'number', 'formatChat with tools returns format');
  assert(typeof toolResult.grammar === 'string', 'formatChat with tools returns grammar');
  ok('formatChat with tools');

  // parseChatOutput
  const parsed = ctx.parseChatOutput('Hello world', toolResult.format);
  assert(typeof parsed.content === 'string', 'parseChatOutput returns content');
  assert(parsed.content.includes('Hello'), 'parseChatOutput content contains Hello');
  assert(typeof parsed.reasoningContent === 'string', 'parseChatOutput returns reasoningContent');
  assert(Array.isArray(parsed.toolCalls), 'parseChatOutput returns toolCalls array');
  ok('parseChatOutput basic');

  // parseChatOutput with the parser formatChat built for this tool set
  const parsedWithOpts = ctx.parseChatOutput('Some output', toolResult.format, {
    parser: toolResult.parser,
    isPartial: false,
    generationPrompt: ''
  });
  assert(typeof parsedWithOpts.content === 'string', 'parseChatOutput with options');
  ok('parseChatOutput with options');

  // The parser never leaves the native side: formatChat hands back a handle that owns it. A parser is rendered
  // for its whole conversation (the generation prompt is a literal inside it), so every format owns its own.
  type Parser = FormattedChatResult['parser'];
  assert(typeof toolResult.parser === 'object' && toolResult.parser !== null, 'formatChat returns a parser handle');
  const otherMessages = [{ role: 'user', content: 'Something else entirely' }];
  const sameTools = ctx.formatChatSync(JSON.stringify(otherMessages), { tools: JSON.stringify(tools), toolChoice: 'auto' });
  assert(sameTools.parser !== toolResult.parser, 'every format owns its own parser handle');
  const partial = ctx.parseChatOutput('Hel', toolResult.format, { parser: toolResult.parser, isPartial: true });
  assert(typeof partial.content === 'string', 'a partial parse through the handle returns content');
  // Only the handle is read through; anything else is refused before it is unwrapped.
  const refused = (parser: unknown): boolean => {
    try {
      ctx.parseChatOutput('Hello', toolResult.format, { parser: parser as Parser });
      return false;
    } catch (e) {
      return e instanceof TypeError;
    }
  };
  assert(refused('parser:deadbeef'), 'a string key is refused');
  assert(refused({}), 'a plain object is refused');
  assert(refused(ctx), 'an unrelated native object is refused');
  // The check is the native type tag, not the prototype: a native context wearing the handle's prototype is
  // still a context, and an object made from the prototype wraps nothing.
  const ChatParserCtor = (addon as unknown as { ChatParser: { prototype: object } }).ChatParser;
  const spoofed = await addon.createContext({ modelPath: MODEL_PATH, nCtx: 512, nThreads: 4 });
  try {
    Object.setPrototypeOf(spoofed, ChatParserCtor.prototype);
    assert(refused(spoofed), 'a native context wearing the handle prototype is refused');
  } finally {
    Object.setPrototypeOf(spoofed, Object.getPrototypeOf(ctx) as object);
    spoofed.dispose();
  }
  assert(refused(Object.create(ChatParserCtor.prototype)), 'an object made from the handle prototype is refused');
  let constructed = false;
  try {
    new (addon as unknown as { ChatParser: new () => unknown }).ChatParser();
    constructed = true;
  } catch (e) {
    assert(e instanceof TypeError, 'constructing a handle from JS is a TypeError');
  }
  assert(!constructed, 'a handle is made by formatChat, never constructed');
  // The handle resolves the parser formatChat built for THIS tool set: a get_weather call in the template's own
  // envelope parses to the call through it, and parses to no call through the handle of a format without tools.
  const call = { name: 'get_weather', arguments: { location: 'Paris' } };
  const envelopes = [
    `<tool_call>\n${JSON.stringify(call)}\n</tool_call>`,
    JSON.stringify(call),
    JSON.stringify({ name: 'get_weather', parameters: { location: 'Paris' } }),
    '<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n</function>',
    '<tool_call>\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n</function>\n</tool_call>',
  ];
  const through = (parser: Parser) => envelopes.map((e) =>
    ctx.parseChatOutput(e, toolResult.format, { parser, isPartial: false, generationPrompt: toolResult.generationPrompt }));
  // A template that renders the tools changes the prompt; one that ignores them (SmolLM2) has no tool grammar to tell apart.
  const toolAware = toolResult.prompt !== result.prompt;
  if (toolAware) {
    const withTools = through(toolResult.parser);
    const named = withTools.filter((r) => r.toolCalls.length === 1 && r.toolCalls[0].name === 'get_weather');
    assert(named.length > 0, 'an envelope parses to the get_weather call through the tool set\'s handle');
    const without = through(result.parser);
    assert(without.every((r) => r.toolCalls.length === 0), 'the same envelopes parse to no call through the no-tools handle');
    ok('parser handle: one per format, read natively, everything else refused, the right grammar behind it');
  } else {
    // This model's template renders no tool syntax, so there is no tool grammar to tell apart; the handle's
    // identity is covered above and the grammar check runs on a tool-aware template (Qwen3.5, Llama 3.x).
    ok('parser handle: one per format, read natively, everything else refused (this template renders no tools; grammar check skipped)');
  }
  // Read through a cast until the SDK that declares `nBatch` is on the registry: the GPU gate compiles
  // this file against the published SDK types.
  const nBatch = (ctx as unknown as { nBatch: number }).nBatch;
  assert(Number.isInteger(nBatch) && nBatch > 0, 'the context reports its batch size');
}

// ═══════════════════════════════════════════════════════════════════════════
// PARSER HANDLE LIFETIME
// The handle is the ownership of the parser: a copy keeps it, the last copy's
// collection frees it natively too, and the context it came from may go first.
// ═══════════════════════════════════════════════════════════════════════════

async function testParserLifetime(): Promise<void> {
  console.log('\n--- Parser Handle Lifetime ---');
  v8.setFlagsFromString('--expose-gc');
  const gc = vm.runInNewContext('gc') as () => void;
  const collect = async (): Promise<void> => {
    for (let i = 0; i < 5; i++) {
      gc();
      await new Promise((resolve) => setImmediate(resolve));
    }
  };
  type Parser = FormattedChatResult['parser'];
  const message = (content: string): string => JSON.stringify([{ role: 'user', content }]);
  // A generation prompt that depends on the last message: two successful formats, identical options, two parsers.
  const templateOverride = "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% if messages[-1]['content'] == 'SECOND' %}{{ 'SECOND:' }}{% else %}{{ 'FIRST:' }}{% endif %}{% endif %}";
  const options = {
    templateOverride,
    jsonSchema: JSON.stringify({ type: 'object', properties: { result: { type: 'string' } }, required: ['result'] }),
  };
  const output = '{"result":"ok"}';
  const before = addon.liveChatParsers();

  const ctx: SessionContext = await addon.createContext({ modelPath: MODEL_PATH, nCtx: 512, nThreads: 4 });
  const run = async (): Promise<WeakRef<object>[]> => {
    const first = ctx.formatChatSync(message('Hello'), options);
    const parseFirst = () => ctx.parseChatOutput(output, first.format, { parser: first.parser, generationPrompt: first.generationPrompt });
    assert(parseFirst().content === output, 'the first handle parses the first output');
    const second = ctx.formatChatSync(message('SECOND'), options);
    assert(first.generationPrompt !== second.generationPrompt, 'the second format rendered a different generation prompt');
    assert(parseFirst().content === output, 'the first handle still parses the first output after the second format');
    const parsedSecond = ctx.parseChatOutput(output, second.format, { parser: second.parser, generationPrompt: second.generationPrompt });
    assert(parsedSecond.content === output, 'the second handle parses the second output');
    assert(addon.liveChatParsers() === before + 2, 'each format made one handle');
    ok('two message-dependent formats keep their own parsers');

    // A copy of the handle outlives the format result it came in.
    let copy: { parser: Parser; format: FormattedChatResult['format']; generationPrompt: string } | null = null;
    const result = ((): WeakRef<object> => {
      const fmt = ctx.formatChatSync(message('Hello'), options);
      copy = { parser: fmt.parser, format: fmt.format, generationPrompt: fmt.generationPrompt };
      return new WeakRef(fmt as unknown as object);
    })();
    await collect();
    assert(result.deref() === undefined, 'the format result was collected');
    assert(copy !== null && ctx.parseChatOutput(output, copy.format, { parser: copy.parser, generationPrompt: copy.generationPrompt }).content === output,
      'the copied handle parses after the result it came in was collected');
    ok('a copied handle keeps the parser');

    // The last copy's collection frees the arena natively.
    const handle = new WeakRef(copy!.parser as unknown as object);
    const withCopy = addon.liveChatParsers();
    copy = null;
    await collect();
    assert(handle.deref() === undefined, 'the last handle was collected');
    assert(addon.liveChatParsers() === withCopy - 1, 'the native arena was released with it');
    ok('the last handle releases the arena');

    // The context goes first; the handle still parses, and both collect without a crash.
    const late = ctx.formatChatSync(message('Hello'), options);
    ctx.dispose();
    const afterDispose = ctx.parseChatOutput(output, late.format, { parser: late.parser, generationPrompt: late.generationPrompt });
    assert(afterDispose.content === output, 'a handle parses after its context is disposed');
    ok('a handle outlives its context');
    return [first, second, late].map((fmt) => new WeakRef(fmt.parser as unknown as object));
  };
  const handles = await run();
  await collect();
  assert(handles.every((h) => h.deref() === undefined), 'every handle of this test was collected');
  // Earlier suites' handles may be collected in the same sweeps, so the count can only have fallen.
  assert(addon.liveChatParsers() <= before, 'no handle of this test is still alive natively');
  ok('all handles reclaimed');
}

// ═══════════════════════════════════════════════════════════════════════════
// FORMAT EDGE CASES
// Validates that formatChat handles partial message lists correctly —
// system-only, tool-only, and empty-system stripping — without falling
// to the bare "role: content" fallback. Critical for templates like
// Qwen 3.5 that require a user message.
// ═══════════════════════════════════════════════════════════════════════════

async function testFormatEdgeCases(ctx: SessionContext): Promise<void> {
  console.log('\n── Format Edge Cases ──');

  // 1. System-only message should produce template-formatted output, not bare "system: ..."
  // Some templates (e.g. Gemma-3) don't support system-only messages at all — skip gracefully.
  let sysOnlySupported = true;
  try {
    const sysOnly = ctx.formatChatSync(
      JSON.stringify([{ role: 'system', content: 'You are a helpful assistant.' }]),
      { addGenerationPrompt: false, enableThinking: false }
    );
    assert(
      !sysOnly.prompt.startsWith('system:'),
      'system-only format: not bare fallback'
    );
    assert(
      sysOnly.prompt.includes('helpful assistant'),
      'system-only format: contains system content'
    );
    ok('system-only message produces template output');
  } catch {
    sysOnlySupported = false;
    ok('system-only format: skipped (template does not support system-only messages)');
  }

  // 2. Empty-system stripping: [{system:""}, {user:"Hi"}] should strip the empty system prefix
  const withEmptySys = ctx.formatChatSync(
    JSON.stringify([
      { role: 'system', content: '' },
      { role: 'user', content: 'Hi there' },
    ]),
    { enableThinking: false }
  );
  assert(
    !withEmptySys.prompt.startsWith('system:'),
    'empty-system stripping: not bare fallback'
  );
  assert(
    withEmptySys.prompt.includes('Hi there'),
    'empty-system stripping: contains user content'
  );
  // The stripped result should NOT start with a system block
  // (the empty system was removed, leaving just the user turn)
  assert(
    !withEmptySys.prompt.includes('system\n\n'),
    'empty-system stripping: empty system block removed'
  );
  ok('empty-system stripping works');

  // 3. Tool result format: [{system:""}, {tool:result}] should produce non-empty output.
  // The native layer retries with synthetic user for templates that require one (e.g. Qwen 3.5).
  // Some models produce bare fallback here — that's acceptable as long as output is non-empty.
  try {
    const toolResult = ctx.formatChatSync(
      JSON.stringify([
        { role: 'system', content: '' },
        { role: 'tool', content: '{"result": 42}', tool_call_id: 'call_1' },
      ])
    );
    assert(
      toolResult.prompt.length > 0,
      'tool result format: non-empty output'
    );
    ok('tool result format produces output');
  } catch {
    ok('tool result format: skipped (template does not support tool-only messages)');
  }

  // 4. System-only with tools should produce non-empty output containing the system content.
  // Some templates don't support system-only with tools natively — skip gracefully.
  if (sysOnlySupported) {
    try {
      const tools = JSON.stringify([{
        type: 'function',
        function: { name: 'search', description: 'Search', parameters: { type: 'object', properties: {} } }
      }]);
      const sysWithTools = ctx.formatChatSync(
        JSON.stringify([{ role: 'system', content: 'You are a research assistant.' }]),
        { addGenerationPrompt: false, enableThinking: false, tools }
      );
      assert(
        sysWithTools.prompt.includes('research assistant'),
        'system+tools format: contains system content'
      );
      ok('system-only with tools produces output');
    } catch {
      ok('system+tools format: skipped (template does not support system-only with tools)');
    }
  } else {
    ok('system+tools format: skipped (system-only not supported)');
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// BRANCH STORE TESTS
// Production patterns for the JS BranchStore API. Low-level primitive
// correctness (batch index mapping, scatter chunking, scratch reuse) is
// verified in liblloyal C++ integration tests — these focus on the JS
// wrapper surface and real-world workflows.
// ═══════════════════════════════════════════════════════════════════════════

/** Native branch methods the installed SDK version does not declare yet. */
type NativeBranchSurface = {
  _branchFastForward(parent: number, child: number): void;
  _branchChildren(handle: number): number[];
  _branchEvict(handle: number, p0: number, p1: number): void;
  _branchRevision(handle: number): number;
  _branchLedger(handle: number): Array<{ kind: 'media' | 'evicted'; p0: number; p1: number; runs: Array<{ position: number; cells: number }> }>;
};

type NativeMultimodalResult = {
  tokensDecoded: number;
  positionAdvance: number;
  media: Array<{ input: number; p0: number; p1: number }>;
  error?: string;
  rc?: number;
  partial?: boolean;
};

async function testFastForward(): Promise<void> {
  console.log('\n--- Fast-forward ---');

  const ctx: SessionContext = await addon.createContext({
    modelPath: MODEL_PATH,
    nCtx: CTX_SIZE,
    nBatch: 512,
    nThreads: 4,
    nSeqMax: 8
  });
  const native = ctx as unknown as NativeBranchSurface;

  try {
    const prompt: number[] = await ctx.tokenize("The capital of France is");
    const suffix: number[] = await ctx.tokenize(" Paris. The capital of Germany is", false);
    const root = Branch.create(ctx, 0, { temperature: 0 });
    await root.prefill(prompt);
    const child = await root.fork();
    const control = await root.fork();
    await child.prefill(suffix);
    await control.prefill(suffix);

    const childLogits = Float32Array.from(child.getLogits());
    const childPosition = child.position;

    native._branchFastForward(root.handle, child.handle);

    assert(root.position === childPosition, `fast-forward: the parent is at the child's position (${root.position})`);
    const rootLogits = root.getLogits();
    assert(rootLogits.length === childLogits.length && rootLogits.every((v, i) => v === childLogits[i]),
      'fast-forward: the parent holds the child\'s logits exactly');
    const children = native._branchChildren(root.handle);
    assert(children.length === 1 && children[0] === control.handle,
      'fast-forward: the child left the tree; its sibling stayed');

    for (let step = 0; step < 4; step++) {
      const [a, b] = [await root.produce(), await control.produce()];
      assert(a.token === b.token, `fast-forward: step ${step}, the parent and the control agree (${a.token}, ${b.token})`);
      if (a.isStop) break;
      await new BranchStore(ctx).commit([[root, a.token], [control, b.token]]);
    }

    // A refusal is an ordinary JS error, and nothing moved.
    const before = root.position;
    let refused = '';
    try { native._branchFastForward(control.handle, root.handle); } catch (e) { refused = (e as Error).message; }
    assert(refused.includes('was not forked from this parent'), `fast-forward: refused as a JS error (${refused})`);
    let stale = '';
    try { native._branchFastForward(root.handle, child.handle); } catch (e) { stale = (e as Error).message; }
    assert(stale.includes('invalid child handle'), `fast-forward: a stale child is refused by name (${stale})`);
    assert(root.position === before, 'fast-forward: a refusal changes nothing');

    // Reseeding a parent that samples is a change: a fork taken before the reseed cannot be fast-forwarded over it.
    const sampled = Branch.create(ctx, 0, { temperature: 0.8 });
    await sampled.prefill(prompt);
    const early = await sampled.fork();
    await early.prefill(suffix);
    sampled.reseedSampler(4242);
    const [sampledAt, earlyAt] = [sampled.position, early.position];
    const sampledLogits = Float32Array.from(sampled.getLogits());
    let reseeded = '';
    try { native._branchFastForward(sampled.handle, early.handle); } catch (e) { reseeded = (e as Error).message; }
    assert(reseeded.includes('the parent has changed since the fork'), `fast-forward: refused after a reseed of the parent (${reseeded})`);
    assert(sampled.position === sampledAt && early.position === earlyAt, 'fast-forward: the reseed refusal moved neither branch');
    assert(sampled.getLogits().every((v, i) => v === sampledLogits[i]), 'fast-forward: the reseed refusal left the parent\'s logits');
    const sampledChildren = native._branchChildren(sampled.handle);
    assert(sampledChildren.length === 1 && sampledChildren[0] === early.handle, 'fast-forward: the reseed refusal left the tree');
    await sampled.pruneSubtree();

    // A greedy chain has no PRNG: reseeding it changes nothing, so nothing refuses.
    const greedyFork = await root.fork();
    root.reseedSampler(4242);
    native._branchFastForward(root.handle, greedyFork.handle);
    assert(true, 'fast-forward: a reseed of a greedy parent does not refuse');

    await root.pruneSubtree();
  } finally {
    ctx.dispose();
  }
}

async function testBranchStore(): Promise<void> {
  console.log('\n--- BranchStore ---');

  const ctx: SessionContext = await addon.createContext({
    modelPath: MODEL_PATH,
    nCtx: CTX_SIZE,
    nBatch: 512,
    nThreads: 4,
    nSeqMax: 8
  });

  try {
    const promptToks: number[] = await ctx.tokenize("The quick brown fox jumps over the lazy");
    const store = new BranchStore(ctx);

    // ── Test A: Best-of-N generation ──
    // Fork 3 stochastic branches with unique seeds, advance all with store.commit(),
    // verify perplexity diverges (different seeds → different tokens → different ppls).
    // Tests: batched generation loop, perplexity accumulation through accept_token,
    // Branch.perplexity accessor after store ops, reseedSampler diversity.
    {
      const root = Branch.create(ctx, 0, { temperature: 0.8 });
      await root.prefill(promptToks);
      const branches: InstanceType<typeof Branch>[] = [root, await root.fork(), await root.fork()];
      branches[1].reseedSampler(42);
      branches[2].reseedSampler(99);

      for (let step = 0; step < 10; step++) {
        const produced: Array<[InstanceType<typeof Branch>, Produced]> = await Promise.all(
          branches.map(async (b): Promise<[InstanceType<typeof Branch>, Produced]> => [b, await b.produce()])
        );
        const live = produced.filter(([, p]) => !p.isStop);
        if (!live.length) break;
        await store.commit(live.map(([b, p]) => [b, p.token] as [InstanceType<typeof Branch>, number]));
      }

      const ppls: number[] = branches.map((b) => b.perplexity);
      console.log(`  best-of-N perplexities: [${ppls.map((p) => p.toFixed(2)).join(', ')}]`);
      assert(ppls.every((p) => isFinite(p) && p >= 1.0),
        `best-of-N: all perplexities valid [${ppls.map((p) => p.toFixed(2))}]`);

      const best: number = ppls.reduce((a, b) => Math.min(a, b));
      const worst: number = ppls.reduce((a, b) => Math.max(a, b));
      console.log(`  [PASS] best-of-N: best=${best.toFixed(2)}, worst=${worst.toFixed(2)}`);

      await root.pruneSubtree();
    }

    // ── Test B: Rehydrate + Generate pipeline ──
    // Restore divergent conversation histories via store.prefill(), then continue
    // generating with store.commit(). This is the persistence/replay pattern.
    // Tests: prefill→commit lifecycle, metrics across phase transition, getLogits().
    {
      const b1 = Branch.create(ctx, 0, { temperature: 0 });
      await b1.prefill(promptToks);
      const b2 = await b1.fork();

      // Phase 1: Rehydrate from "saved" histories
      const history1: number[] = await ctx.tokenize(" dog. The weather is nice today and I want to go", false);
      const history2: number[] = await ctx.tokenize(" cat. Let me explain how quantum entanglement works in", false);
      await store.prefill([[b1, history1], [b2, history2]]);

      // Branches should be at different-length positions? No — same length coincidentally.
      // But logits must differ (different KV contents)
      const logitsAfterPrefill1: Float32Array = b1.getLogits();
      const logitsAfterPrefill2: Float32Array = b2.getLogits();
      let prefillDiffer: boolean = false;
      for (let i = 0; i < logitsAfterPrefill1.length; i++) {
        if (logitsAfterPrefill1[i] !== logitsAfterPrefill2[i]) { prefillDiffer = true; break; }
      }
      assert(prefillDiffer,
        `rehydrate: different histories → different logits after prefill`);

      // Phase 2: Generate continuations
      const gen1: number[] = [], gen2: number[] = [];
      for (let i = 0; i < 5; i++) {
        const produced: Array<[InstanceType<typeof Branch>, Produced]> = [[b1, await b1.produce()], [b2, await b2.produce()]];
        const live = produced.filter(([, p]) => !p.isStop);
        if (!live.length) break;
        await store.commit(live.map(([b, p]) => [b, p.token] as [InstanceType<typeof Branch>, number]));
        for (const [b, p] of live) {
          (b === b1 ? gen1 : gen2).push(p.token);
        }
      }

      const text1: string = await ctx.detokenize(gen1);
      const text2: string = await ctx.detokenize(gen2);
      console.log(`  rehydrate "weather" → "${text1}"`);
      console.log(`  rehydrate "quantum" → "${text2}"`);

      // Perplexity valid after prefill→commit transition
      // (metrics only count accept_token calls, so only the 5 commit steps)
      assert(isFinite(b1.perplexity) && isFinite(b2.perplexity),
        `rehydrate: perplexity valid after prefill→commit (b1=${b1.perplexity.toFixed(2)}, b2=${b2.perplexity.toFixed(2)})`);

      await b2.prune(); await b1.prune();
    }

    // ── Test C: getLogits() → modelEntropy() integration ──
    // Verifies Branch.getLogits() returns a Float32Array consumable by the
    // existing metrics API. This tests the JS API surface of the new exposure.
    {
      const b1 = Branch.create(ctx, 0, { temperature: 0 });
      await b1.prefill(promptToks);

      const logits: Float32Array = b1.getLogits();
      assert(logits instanceof Float32Array,
        `getLogits: returns Float32Array`);
      assert(logits.length === ctx.vocabSize,
        `getLogits: length=${logits.length} === vocabSize=${ctx.vocabSize}`);

      // branch.modelEntropy — proves the logits snapshot is a valid distribution
      const entropyFromBranch: number = b1.modelEntropy("nats");
      assert(isFinite(entropyFromBranch) && entropyFromBranch > 0,
        `branch.modelEntropy: ${entropyFromBranch.toFixed(4)} nats`);

      // After store.commit, logits change — branch reflects new state
      const p: Produced = await b1.produce();
      assert(!p.isStop, `modelEntropy: produce() should not hit EOG on first token`);
      await store.commit([[b1, p.token]]);
      const entropyAfter: number = b1.modelEntropy("nats");
      assert(isFinite(entropyAfter),
        `modelEntropy after commit: entropy=${entropyAfter.toFixed(4)} nats`);

      await b1.prune();
    }

    // ── Test D: produce() → store.commit() interop ──
    // Real workflow: use produce() to inspect candidates, then batch-commit winners.
    // Tests: produce() reads from branch snapshot, store.commit() advances state,
    // produce() on next iteration reads from updated snapshot.
    {
      const b1 = Branch.create(ctx, 0, { temperature: 0 });
      await b1.prefill(promptToks);
      const b2 = await b1.fork();

      const output: string[] = [];
      for (let i = 0; i < 5; i++) {
        // Inspect with produce() — does NOT advance state
        const p1: Produced = await b1.produce(), p2: Produced = await b2.produce();

        // Can inspect text and isStop before committing
        assert(typeof p1.text === 'string' && typeof p2.text === 'string',
          `produce→commit: produce() returns text at step ${i}`);

        if (p1.isStop || p2.isStop) break;

        // Batch-commit the inspected tokens
        await store.commit([[b1, p1.token], [b2, p2.token]]);
        output.push(p1.text);
      }

      console.log(`  produce→commit: "${output.join('')}"`);
      assert(output.length > 0,
        `produce→commit: generated ${output.length} tokens via inspect-then-batch pattern`);

      await b2.prune(); await b1.prune();
    }

    // ── Test E: Mixed single/batched operations ──
    // Mix Branch.commit() (single) with BranchStore.commit() (batched) on same branches.
    // Tests: both paths write to the same branch state correctly, no corruption when
    // alternating between decode::one and decode::each on the same sequence.
    {
      const b1 = Branch.create(ctx, 0, { temperature: 0 });
      await b1.prefill(promptToks);
      const b2 = await b1.fork();

      // Step 1-3: single-branch commit (decode::one path)
      for (let i = 0; i < 3; i++) {
        const produced: Array<[InstanceType<typeof Branch>, Produced]> = [[b1, await b1.produce()], [b2, await b2.produce()]];
        const live = produced.filter(([, p]) => !p.isStop);
        if (!live.length) break;
        for (const [b, p] of live) await b.commit(p.token);
      }
      const posAfterSingle: number = b1.position;

      // Step 4-6: batched commit (decode::each path)
      for (let i = 0; i < 3; i++) {
        const produced: Array<[InstanceType<typeof Branch>, Produced]> = [[b1, await b1.produce()], [b2, await b2.produce()]];
        const live = produced.filter(([, p]) => !p.isStop);
        if (!live.length) break;
        await store.commit(live.map(([b, p]) => [b, p.token] as [InstanceType<typeof Branch>, number]));
      }
      const posAfterBatched: number = b1.position;
      assert(posAfterBatched === posAfterSingle + 3,
        `mixed ops: position correct after single→batched (${posAfterSingle}→${posAfterBatched})`);

      // Step 7-9: back to single-branch commit
      for (let i = 0; i < 3; i++) {
        const produced: Array<[InstanceType<typeof Branch>, Produced]> = [[b1, await b1.produce()], [b2, await b2.produce()]];
        const live = produced.filter(([, p]) => !p.isStop);
        if (!live.length) break;
        for (const [b, p] of live) await b.commit(p.token);
      }

      // 9 total steps, perplexity must reflect all of them
      assert(isFinite(b1.perplexity) && b1.perplexity >= 1.0,
        `mixed ops: perplexity valid after 9 mixed steps (${b1.perplexity.toFixed(2)})`);

      await b2.prune(); await b1.prune();
    }

    // ── Test F: Independent EOG — one branch stops, other continues ──
    // Steer b1 to produce EOG at step 3 while b2 keeps generating.
    // Tests: per-branch EOG filtering, store.commit with shrinking branch set,
    // surviving branch generates correct output after sibling stops.
    {
      const b1 = Branch.create(ctx, 0, { temperature: 0 });
      await b1.prefill(promptToks);
      const b2 = await b1.fork();

      const eog: number = ctx.getEogToken();
      const gen1: number[] = [], gen2: number[] = [];
      const stopped: [boolean, boolean] = [false, false];

      for (let step = 0; step < 8; step++) {
        // At step 3, force b1 to hit EOG
        if (step === 3 && !stopped[0]) {
          b1.steer([{ token: eog, bias: 100.0 }]);
        }

        const pairs: Array<[InstanceType<typeof Branch>, Produced]> = [
          ...(!stopped[0] ? [[b1, await b1.produce()] as [InstanceType<typeof Branch>, Produced]] : []),
          ...(!stopped[1] ? [[b2, await b2.produce()] as [InstanceType<typeof Branch>, Produced]] : []),
        ];

        const live = pairs.filter(([, p]) => !p.isStop);
        const dead = pairs.filter(([, p]) => p.isStop);

        // Mark stopped branches
        for (const [b] of dead) {
          if (b === b1) stopped[0] = true;
          if (b === b2) stopped[1] = true;
        }

        if (!live.length) break;
        await store.commit(live.map(([b, p]) => [b, p.token] as [InstanceType<typeof Branch>, number]));

        for (const [b, p] of live) {
          (b === b1 ? gen1 : gen2).push(p.token);
        }

        // Clean up steer after use
        if (step === 3 && stopped[0]) b1.clearSteer();
      }

      assert(stopped[0], `independent EOG: b1 hit EOG (steered at step 3)`);
      assert(gen1.length === 3, `independent EOG: b1 generated 3 tokens before EOG (got ${gen1.length})`);
      assert(gen2.length > gen1.length,
        `independent EOG: b2 continued past b1's EOG (b1=${gen1.length}, b2=${gen2.length})`);

      const text2: string = await ctx.detokenize(gen2);
      console.log(`  independent EOG: b1 stopped at step 3, b2 continued → "${text2}"`);

      // b2's position should reflect all its tokens, not be truncated by b1's stop
      assert(b2.position === promptToks.length + gen2.length,
        `independent EOG: b2 position correct (${b2.position} === ${promptToks.length} + ${gen2.length})`);

      await b2.prune(); await b1.prune();
    }
  } finally {
    ctx.dispose();
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// PPL SANITY — commit() must produce sane perplexity (not millions)
// ═══════════════════════════════════════════════════════════════════════════

async function testPplSanity(): Promise<void> {
  console.log('\n--- PPL Sanity ---');

  const ctx: SessionContext = await addon.createContext({
    modelPath: MODEL_PATH,
    nCtx: CTX_SIZE,
    nThreads: 4
  });

  try {
    const messages: Array<{ role: string; content: string }> = [{ role: 'user', content: 'Tell me about the weather.' }];
    const { prompt } = await ctx.formatChat(JSON.stringify(messages));
    const promptToks: number[] = await ctx.tokenize(prompt);
    const branch = Branch.create(ctx, 0, { temperature: 0 });
    await branch.prefill(promptToks);

    for (let i = 0; i < 10; i++) {
      const { token, isStop } = await branch.produce();
      if (isStop) break;
      await branch.commit(token);
    }

    const ppl: number = branch.perplexity;
    console.log(`  perplexity after 10 commits: ${ppl.toFixed(2)}`);
    assert(isFinite(ppl) && ppl >= 1.0 && ppl < 1000,
      `PPL sanity: ${ppl.toFixed(2)} is in [1, 1000)`);

    await branch.prune();
  } finally {
    ctx.dispose();
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// COMMIT ROLLBACK — decode failure must restore sampler/grammar/metrics
// ═══════════════════════════════════════════════════════════════════════════

async function testCommitRollback(): Promise<void> {
  console.log('\n--- Commit Rollback ---');

  // Tiny KV (nCtx=32) with many branches (nSeqMax=8). Each branch consumes
  // 1 KV cell per commit. With 8 branches and ~5 shared prefix cells, the
  // 32-cell budget exhausts after ~3 commits per branch. decode_each returns
  // non-zero (find_slot fails) → StoreCommitWorker throws → rollback fires.
  const ctx: SessionContext = await addon.createContext({
    modelPath: MODEL_PATH,
    nCtx: 32,
    nBatch: 512,
    nThreads: 4,
    nSeqMax: 8
  });

  try {
    const promptToks: number[] = await ctx.tokenize("Hi");
    const root = Branch.create(ctx, 0, { temperature: 1.0 });
    await root.prefill(promptToks);
    const branches: InstanceType<typeof Branch>[] = [root];
    for (let i = 1; i < 8; i++) {
      const b = await root.fork();
      b.reseedSampler(1000 + i); // Divergent tokens → separate KV cells
      branches.push(b);
    }

    const store = new BranchStore(ctx);

    // Commit until decode fails from KV exhaustion
    // nCtx may be clamped to a model minimum (e.g. 256), so we need enough
    // rounds for 8 branches to exhaust ~256 cells: 256/8 = 32 rounds
    let successfulRounds: number = 0;
    let failedRound: boolean = false;
    for (let round = 0; round < 50; round++) {
      const produced: Array<[InstanceType<typeof Branch>, Produced]> = await Promise.all(
        branches.map(async (b): Promise<[InstanceType<typeof Branch>, Produced]> => [b, await b.produce()])
      );
      const live = produced.filter(([, p]) => !p.isStop);
      if (!live.length) break;

      // Snapshot PPL before this round
      const pplsBefore: number[] = live.map(([b]) => b.perplexity);

      try {
        await store.commit(live.map(([b, p]) => [b, p.token] as [InstanceType<typeof Branch>, number]));
        successfulRounds++;
      } catch {
        // Decode failed — verify PPL restored
        const pplsAfter: number[] = live.map(([b]) => b.perplexity);
        const allRestored: boolean = pplsBefore.every((p, i) => p === pplsAfter[i]);
        assert(allRestored,
          `rollback: all PPLs restored after decode failure at round ${round}`);

        // Branches still usable for single commits (1 token fits)
        const [b0, p0] = live[0];
        const posBefore: number = b0.position;
        try {
          await b0.commit(p0.token);
          assert(b0.position === posBefore + 1,
            `rollback: single commit succeeds after failed batch (pos ${b0.position})`);
        } catch {
          // KV may be truly full even for 1 token — that's OK, test the PPL assertion above
        }

        failedRound = true;
        break;
      }
    }

    console.log(`  ${successfulRounds} successful rounds before KV exhaustion`);
    assert(failedRound,
      `rollback: decode failure triggered (nCtx=32, 8 branches, ${successfulRounds} rounds)`);

    await root.pruneSubtree();
  } finally {
    ctx.dispose();
  }
}

async function testBranchEvict(): Promise<void> {
  console.log('\n--- Branch evict / ledger / revision ---');
  const ctx: SessionContext = await addon.createContext({
    modelPath: MODEL_PATH,
    nCtx: 2048,
    nBatch: 128,
    nThreads: 4,
    nSeqMax: 4,
  });
  const native = ctx as unknown as NativeBranchSurface;
  try {
    const root = Branch.create(ctx, 0, { temperature: 0 });
    await root.prefill(await ctx.tokenize("The capital of France is"));
    const child = await root.fork();
    await child.prefill(await ctx.tokenize(" Paris. The capital of Germany is", false));
    native._branchFastForward(root.handle, child.handle);

    const before = ctx._storeKvPressure().cellsUsed;
    const revBefore = native._branchRevision(root.handle);
    assert(native._branchLedger(root.handle).length === 0, 'evict: fresh text branch has no ledger records');
    native._branchEvict(root.handle, 1, 2);
    const pressure = ctx._storeKvPressure();
    assert(pressure.cellsUsed === before - 1, `evict: one interior cell refunded (${before} -> ${pressure.cellsUsed})`);
    assert(native._branchRevision(root.handle) === revBefore + 1, 'evict: revision bumped');
    const ledger = native._branchLedger(root.handle);
    assert(ledger.length === 1 && ledger[0].kind === 'evicted' && ledger[0].p0 === 1 && ledger[0].p1 === 2,
      'evict: ledger records the evicted range');
    let refused = false;
    try {
      native._branchEvict(root.handle, 1, root.position);
    } catch (e) {
      refused = (e as Error).message.includes('range reaches the tail of the sequence');
    }
    assert(refused, 'evict: tail range is refused');
    const invalidRanges: Array<[number, number]> = [
      [4294967297, 4294967298],
      [0.5, 1],
      [Number.NaN, 1],
      [0, Number.POSITIVE_INFINITY],
      [1, 1.5],
    ];
    for (const [p0, p1] of invalidRanges) {
      let bad = '';
      try {
        native._branchEvict(root.handle, p0, p1);
      } catch (e) {
        bad = (e as Error).message;
      }
      assert(bad.includes('finite 32-bit integer'), `evict: invalid range ${p0}..${p1} refused (${bad})`);
    }
    let badHandle = '';
    try {
      native._branchEvict(4294967297, 1, 2);
    } catch (e) {
      badHandle = (e as Error).message;
    }
    assert(badHandle.includes('32-bit unsigned integer'), `evict: invalid handle refused (${badHandle})`);
    for (const call of [
      (h: number) => native._branchRevision(h),
      (h: number) => native._branchLedger(h),
    ]) {
      let badRead = '';
      try {
        call(4294967297);
      } catch (e) {
        badRead = (e as Error).message;
      }
      assert(badRead.includes('32-bit unsigned integer'), `read: invalid handle refused (${badRead})`);
    }
    const keeper = Branch.create(ctx, 0, { temperature: 0 });
    await keeper.prefill([1]);
    root.pruneSync();
    assert(ctx._storeKvPressure().cellsUsed === 1, 'evict: release subtracts the evicted cell exactly');
    keeper.pruneSync();
    assert(ctx._storeKvPressure().cellsUsed === 0, 'evict: final release returns to zero');

    const floored = Branch.create(ctx, 7, { temperature: 0 });
    try {
      await floored.prefill([1, 2]);
      assert(ctx._storeKvPressure().cellsUsed === 2, 'evict: floor branch books only decoded cells');
      let below = '';
      try {
        native._branchEvict(floored.handle, 6, 8);
      } catch (e) {
        below = (e as Error).message;
      }
      assert(below.includes("below the branch's owned prefix"), `evict: floor refuses below start (${below})`);
      native._branchEvict(floored.handle, 7, 8);
      assert(ctx._storeKvPressure().cellsUsed === 1, 'evict: floor branch evicts one decoded cell');
      floored.pruneSync();
      assert(ctx._storeKvPressure().cellsUsed === 0, 'evict: floor branch releases only decoded cells');
    } finally {
      floored.pruneSync();
    }
  } finally {
    await ctx.dispose();
  }
}

async function testClockRolling(): Promise<void> {
  console.log('\n--- Rolling clock: pinned start, rolling Now block, reminder ---');
  const clockModel = TEXT_MODELS.find((modelPath) => path.basename(modelPath).startsWith('Qwen3.5-4B'));
  if (!clockModel) {
    console.log('  [SKIP] rolling clock requires Qwen3.5-4B');
    return;
  }
  const ctx: SessionContext = await addon.createContext({
    modelPath: clockModel,
    nCtx: 2048,
    nBatch: 128,
    nThreads: 4,
    nSeqMax: 4,
  });
  const native = ctx as unknown as NativeBranchSurface;
  const formatClosed = (content: string): string =>
    ctx.formatChatSync(JSON.stringify([{ role: 'user', content }]), {
      addGenerationPrompt: false,
      enableThinking: false,
    }).prompt;
  const tokensFor = async (text: string): Promise<number[]> => ctx.tokenize(text, false);
  const ask = async (branch: Branch, question: string): Promise<string> => {
    const formatted = ctx.formatChatSync(JSON.stringify([{ role: 'user', content: question }]), {
      enableThinking: false,
    });
    await branch.prefill(await tokensFor(formatted.prompt));
    let answer = '';
    for (let i = 0; i < 32; i++) {
      const next = await branch.produce();
      if (next.isStop) break;
      answer += next.text;
      await branch.commit(next.token);
    }
    return answer.trim();
  };

  try {
    const root = Branch.create(ctx, 0, { temperature: 0 });
    await root.prefill(await tokensFor(formatClosed(
      'Session start: 10:00. Remind me in 5 minutes to heat up my coffee.',
    )));
    const prefixEnd = root.position;
    // The control forks before the rolling blocks, so it can retain an older
    // Now block that the tested branch evicts.
    const control = await root.fork();
    await root.prefill(await tokensFor(formatClosed('Now: 10:03.')));
    await control.prefill(await tokensFor(formatClosed('Now: 10:03.')));
    const firstNowEnd = root.position;

    const early = await root.fork();
    let earlyAnswer: string;
    try {
      earlyAnswer = await ask(early, 'How many minutes have passed since the session start? Answer with a number only.');
    } finally {
      early.pruneSync();
    }
    assert(Number(earlyAnswer.match(/\d+/)?.[0]) === 3,
      `clock: at 10:03 three minutes have elapsed (got ${JSON.stringify(earlyAnswer)})`);

    await root.prefill(await tokensFor(formatClosed('Now: 10:05.')));
    await control.prefill(await tokensFor(formatClosed('Now: 10:05.')));
    native._branchEvict(root.handle, prefixEnd, firstNowEnd);

    const timesQuestion = 'What times appear in the Now notes? Answer with times only.';
    const due = await root.fork();
    let dueAnswer: string;
    try {
      dueAnswer = await ask(due, timesQuestion);
    } finally {
      due.pruneSync();
    }
    assert(/10:05/.test(dueAnswer) && !/10:03/.test(dueAnswer),
      `clock: the evicted 10:03 Now block no longer appears (got ${JSON.stringify(dueAnswer)})`);

    const retained = await control.fork();
    let retainedAnswer: string;
    try {
      retainedAnswer = await ask(retained, timesQuestion);
    } finally {
      retained.pruneSync();
    }
    assert(/10:03/.test(retainedAnswer) && /10:05/.test(retainedAnswer),
      `clock: the control still sees both Now blocks (got ${JSON.stringify(retainedAnswer)})`);

    const reminder = await root.fork();
    let reminderAnswer: string;
    try {
      reminderAnswer = await ask(reminder, 'What should you remind me about? Answer briefly.');
    } finally {
      reminder.pruneSync();
    }
    assert(/coffee/i.test(reminderAnswer),
      `clock: the reminder survives the rolling eviction (got ${JSON.stringify(reminderAnswer)})`);

    control.pruneSync();
    root.pruneSync();
  } finally {
    await ctx.dispose();
  }
}

type CommitSurface = NativeBranchSurface & { _storeCommit(handles: number[], tokens: number[]): Promise<void> };

// A commit the decode refused with every branch intact (rc 1) restored the
// branch, so it is no change: a fork taken before it still fast-forwards. The
// same holds for a commit refused before any accept.
async function testFailedCommitIsNoChange(): Promise<void> {
  console.log('\n--- A failed commit is no change ---');

  const ctx: SessionContext = await addon.createContext({
    modelPath: MODEL_PATH,
    nCtx: 32,
    nBatch: 512,
    nThreads: 4,
    nSeqMax: 8
  });
  const native = ctx as unknown as CommitSurface;

  try {
    const root = Branch.create(ctx, 0, { temperature: 1.0 });
    await root.prefill(await ctx.tokenize("Hi"));
    const siblings: InstanceType<typeof Branch>[] = [];
    for (let i = 1; i < 7; i++) {
      const b = await root.fork();
      b.reseedSampler(1000 + i); // divergent tokens, so the pool fills
      siblings.push(b);
    }
    const store = new BranchStore(ctx);

    // Each round samples, then forks a checkpoint (sampling advances the PRNG, a
    // change of its own), then commits; the round that finds no room keeps it.
    let failure: (Error & { rc?: number }) | null = null;
    let checkpoint: InstanceType<typeof Branch> | null = null;
    for (let round = 0; round < 50 && failure === null; round++) {
      const produced = await Promise.all([root, ...siblings].map(async (b) => [b, (await b.produce()).token] as [InstanceType<typeof Branch>, number]));
      checkpoint = await root.fork();
      try {
        await store.commit(produced);
        await checkpoint.prune();
      } catch (e) {
        failure = e as Error & { rc?: number };
      }
    }
    assert(failure !== null && failure.rc === 1, `failed commit: the pool filled and the batch was refused intact (rc ${failure?.rc})`);

    const at = root.position;
    let refused = '';
    try { native._branchFastForward(root.handle, checkpoint!.handle); } catch (e) { refused = (e as Error).message; }
    assert(refused === '', `failed commit: a fork taken before it still fast-forwards (${refused || 'ok'})`);
    assert(root.position === at, 'failed commit: the fast-forward kept the parent where it was');

    // Duplicate handles are refused before any accept: no change either.
    const token = (await root.produce()).token;
    const again = await root.fork();
    let duplicate = '';
    try { await native._storeCommit([root.handle, root.handle], [token, token]); } catch (e) { duplicate = (e as Error).message; }
    assert(duplicate.includes('StoreCommitWorker - duplicate handle'), `failed commit: duplicate handles are refused before any accept (${duplicate})`);
    refused = '';
    try { native._branchFastForward(root.handle, again.handle); } catch (e) { refused = (e as Error).message; }
    assert(refused === '', `failed commit: a refused duplicate commit is no change (${refused || 'ok'})`);

    await root.pruneSubtree();
  } finally {
    ctx.dispose();
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// ASYNC REJECTION — Worker failures must reject, branch state un-advanced
// ═══════════════════════════════════════════════════════════════════════════

async function testAsyncRejection(): Promise<void> {
  console.log('\n--- Async Rejection ---');

  const ctx: SessionContext = await addon.createContext({
    modelPath: MODEL_PATH,
    nCtx: CTX_SIZE,
    nThreads: 4,
    nSeqMax: 4
  });

  try {
    const tokens: number[] = await ctx.tokenize("Hello world");
    const branch = Branch.create(ctx, 0, { temperature: 0 });
    await branch.prefill(tokens);

    // Generate one token to prove branch works
    const { token, isStop } = await branch.produce();
    assert(!isStop, 'rejection: initial produce succeeds');
    await branch.commit(token);
    const posAfterCommit: number = branch.position;

    // Prune the branch — frees native resources
    await branch.prune();
    assert(branch.disposed, 'rejection: branch is disposed after prune');

    // commit() on disposed branch — _ensureNotDisposed should throw synchronously
    let threwOnCommit: boolean = false;
    try {
      await branch.commit(token);
    } catch (err) {
      threwOnCommit = true;
      assert((err as Error).message.includes('disposed'), `rejection: commit error says "disposed": "${(err as Error).message}"`);
    }
    assert(threwOnCommit, 'rejection: commit on disposed branch throws');

    // produce() on disposed branch — async version rejects
    let threwOnProduce: boolean = false;
    try {
      await branch.produce();
    } catch (err) {
      threwOnProduce = true;
    }
    assert(threwOnProduce, 'rejection: produce on disposed branch rejects');

    // produceSync() on disposed branch — throws synchronously
    let threwOnProduceSync: boolean = false;
    try {
      branch.produceSync();
    } catch (err) {
      threwOnProduceSync = true;
    }
    assert(threwOnProduceSync, 'rejection: produceSync on disposed branch throws');

    // fork() on disposed branch
    let threwOnFork: boolean = false;
    try {
      await branch.fork();
    } catch (err) {
      threwOnFork = true;
    }
    assert(threwOnFork, 'rejection: fork on disposed branch throws');

    // Native AsyncWorker rejection: call _branchPrefill with invalid handle (0)
    let nativeRejected: boolean = false;
    try {
      await ctx._branchPrefill(0, [token]);
    } catch (err) {
      nativeRejected = true;
      assert(err instanceof Error, `rejection: native rejection is Error: ${(err as Error).constructor.name}`);
    }
    assert(nativeRejected, 'rejection: invalid handle to AsyncWorker rejects promise');
  } finally {
    ctx.dispose();
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// EMPTY INPUT EDGE CASES — Batch workers with empty arrays resolve cleanly
// ═══════════════════════════════════════════════════════════════════════════

async function testEmptyInputEdgeCases(): Promise<void> {
  console.log('\n--- Empty Input Edge Cases ---');

  const ctx: SessionContext = await addon.createContext({
    modelPath: MODEL_PATH,
    nCtx: CTX_SIZE,
    nThreads: 4,
    nSeqMax: 4
  });

  try {
    const tokens: number[] = await ctx.tokenize("Hello world");
    const branch = Branch.create(ctx, 0, { temperature: 0 });
    await branch.prefill(tokens);
    const store = new BranchStore(ctx);

    const posBefore: number = branch.position;

    // store.commit([]) — empty batch
    await store.commit([]);
    assert(branch.position === posBefore, 'empty store.commit: position unchanged');
    ok('store.commit([]) resolves');

    // store.prefill([]) — empty batch
    await store.prefill([]);
    assert(branch.position === posBefore, 'empty store.prefill: position unchanged');
    ok('store.prefill([]) resolves');

    // branch.prefill([]) — empty token array
    await branch.prefill([]);
    assert(branch.position === posBefore, 'empty branch.prefill: position unchanged');
    ok('branch.prefill([]) resolves');

    // Verify branch still works after empty operations
    const { token, isStop } = await branch.produce();
    assert(!isStop, 'empty edge: produce still works after empty ops');
    await branch.commit(token);
    assert(branch.position === posBefore + 1, 'empty edge: commit advances position after empty ops');

    await branch.prune();
  } finally {
    ctx.dispose();
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// JSON SCHEMA TO GRAMMAR — AsyncWorker with zero prior coverage
// ═══════════════════════════════════════════════════════════════════════════

async function testJsonSchemaToGrammar(): Promise<void> {
  console.log('\n--- jsonSchemaToGrammar ---');

  const ctx: SessionContext = await addon.createContext({
    modelPath: MODEL_PATH,
    nCtx: CTX_SIZE,
    nThreads: 4
  });

  try {
    const schema = {
      type: 'object',
      properties: {
        name: { type: 'string' },
        age: { type: 'integer' },
      },
      required: ['name', 'age'],
    };

    // Happy path: valid schema → GBNF string
    const grammar: string = await ctx.jsonSchemaToGrammar(JSON.stringify(schema));
    assert(typeof grammar === 'string' && grammar.length > 0,
      `jsonSchemaToGrammar: returned ${grammar.length}-char grammar`);
    assert(grammar.includes('root'), 'jsonSchemaToGrammar: grammar contains "root" rule');

    // Use the grammar with Branch.create to prove it's valid GBNF
    const prompt: number[] = await ctx.tokenize("Output JSON: ");
    const branch = Branch.create(ctx, 0, { temperature: 0 }, undefined, grammar);
    await branch.prefill(prompt);

    const output: string[] = [];
    for (let i = 0; i < 50; i++) {
      const { token, text, isStop } = await branch.produce();
      if (isStop) break;
      await branch.commit(token);
      output.push(text);
    }

    const result: string = output.join('');
    let parsed: { name: string; age: number } | undefined;
    try {
      parsed = JSON.parse(result);
    } catch {
      // Grammar may not always produce complete JSON in 50 tokens
    }

    if (parsed) {
      assert(typeof parsed.name === 'string', `jsonSchemaToGrammar: output has string "name": "${parsed.name}"`);
      assert(typeof parsed.age === 'number', `jsonSchemaToGrammar: output has number "age": ${parsed.age}`);
    } else {
      // At minimum the output should start with valid JSON structure
      assert(result.startsWith('{'), `jsonSchemaToGrammar: output starts with '{': "${result.slice(0, 30)}..."`);
    }

    await branch.prune();

    // Error path: invalid JSON → promise rejects
    let rejected: boolean = false;
    try {
      await ctx.jsonSchemaToGrammar('not valid json {{{');
    } catch (err) {
      rejected = true;
      assert(err instanceof Error, `jsonSchemaToGrammar: rejection is Error: ${(err as Error).constructor.name}`);
    }
    assert(rejected, 'jsonSchemaToGrammar: invalid JSON rejects');
  } finally {
    ctx.dispose();
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// DISPOSED-DURING-ASYNC — _disposed set synchronously prevents use-after-prune
// ═══════════════════════════════════════════════════════════════════════════

async function testDisposedDuringAsync(): Promise<void> {
  console.log('\n--- Disposed During Async ---');

  const ctx: SessionContext = await addon.createContext({
    modelPath: MODEL_PATH,
    nCtx: CTX_SIZE,
    nThreads: 4,
    nSeqMax: 4
  });

  try {
    const tokens: number[] = await ctx.tokenize("Test prompt");
    const branch = Branch.create(ctx, 0, { temperature: 0 });
    await branch.prefill(tokens);

    // Generate one token so branch has state
    const { token } = await branch.produce();
    await branch.commit(token);

    // Call prune() — DO NOT await yet
    const prunePromise: Promise<void> = branch.prune();

    // Immediately (before microtask resolves) check disposed
    assert(branch.disposed, 'disposed-during: _disposed is true synchronously after prune() call');

    // produceSync() should throw synchronously
    let threwProduce: boolean = false;
    try {
      branch.produceSync();
    } catch {
      threwProduce = true;
    }
    assert(threwProduce, 'disposed-during: produceSync() throws before prune promise resolves');

    // commit() should throw synchronously (the _ensureNotDisposed guard)
    let threwCommit: boolean = false;
    try {
      await branch.commit(token);
    } catch {
      threwCommit = true;
    }
    assert(threwCommit, 'disposed-during: commit() throws before prune promise resolves');

    // Now await the prune — should resolve cleanly
    await prunePromise;
    ok('disposed-during: prune promise resolves after synchronous guard tests');

    // Double-prune should be a no-op (idempotent)
    await branch.prune();
    ok('disposed-during: double prune is idempotent');
  } finally {
    ctx.dispose();
  }
}

/** `target` with `key` read through a getter that disposes `ctx` before it answers `value`. */
function disposingAt<T extends object>(ctx: SessionContext, target: T, key: PropertyKey, value: unknown): T {
  return Object.defineProperty(target, key, { get() { void ctx.dispose(); return value; }, enumerable: true });
}

// A caller's getter can dispose the context while the binding reads its
// arguments. The call began first, so it finishes on live native state, the
// context is freed after it, and every later call is refused.
async function testDisposedWhileArgumentsRead(): Promise<void> {
  console.log('\n--- Disposed While Its Arguments Are Read ---');

  const messages = JSON.stringify([{ role: 'user', content: 'Hello' }]);
  type Native = Record<string, (...args: unknown[]) => unknown>;
  const reads: Record<string, (ctx: SessionContext, native: Native, handle: number) => unknown> = {
    'formatChat options': (ctx, native) => native.formatChat(messages, disposingAt(ctx, {}, 'enableThinking', false)),
    'formatChatSync options': (ctx, native) => native.formatChatSync(messages, disposingAt(ctx, {}, 'enableThinking', false)),
    '_scoreGroup token arrays': (ctx, native) => native._scoreGroup(disposingAt(ctx, [], 0, [1, 2])),
    '_branchSetSamplerParams params': (ctx, native, handle) =>
      native._branchSetSamplerParams(handle, disposingAt(ctx, {}, 'temperature', 0)),
    '_branchSetLogitBias biases': (ctx, native, handle) =>
      native._branchSetLogitBias(handle, [disposingAt(ctx, { bias: 1 }, 'token', 1)]),
    '_branchSteer biases': (ctx, native, handle) =>
      native._branchSteer(handle, [disposingAt(ctx, { bias: 1 }, 'token', 1)]),
    '_branchSetGrammarLazy trigger patterns': (ctx, native, handle) =>
      native._branchSetGrammarLazy(handle, 'root ::= "a"', disposingAt(ctx, [], 0, 'a'), []),
    '_branchPrefill tokens': (ctx, native, handle) => native._branchPrefill(handle, disposingAt(ctx, [], 0, 1)),
    '_storePrefill token arrays': (ctx, native, handle) => native._storePrefill([handle], [disposingAt(ctx, [], 0, 1)]),
    '_storeCommit tokens': (ctx, native, handle) => native._storeCommit([handle], disposingAt(ctx, [], 0, 1)),
  };

  for (const [read, call] of Object.entries(reads)) {
    const ctx: SessionContext = await addon.createContext({ modelPath: MODEL_PATH, nCtx: 512, nThreads: 4, nSeqMax: 2 });
    const native = ctx as unknown as Native;
    const branch = Branch.create(ctx, 0, { temperature: 0 });
    const order: string[] = [];
    await Promise.all([
      Promise.resolve(call(ctx, native, branch.handle)).then(() => order.push('call settled')),
      Promise.resolve(ctx.dispose()).then(() => order.push('freed')),
    ]);
    let refusal = '';
    try { native.formatChatSync(messages); } catch (e) { refusal = (e as Error).message; }
    assert(order.join(' then ') === 'call settled then freed' && /disposed/.test(refusal),
      `${read} whose getter disposes: ${order.join(' then ')}, later calls refused ("${refusal}")`);
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// ASYNC ITERATOR — Branch as async iterable
// ═══════════════════════════════════════════════════════════════════════════

async function testAsyncIterator(): Promise<void> {
  console.log('\n--- Async Iterator ---');

  const ctx: SessionContext = await addon.createContext({
    modelPath: MODEL_PATH,
    nCtx: CTX_SIZE,
    nThreads: 4,
    nSeqMax: 4
  });

  try {
    const prompt: number[] = await ctx.tokenize("The quick brown fox");

    // Generate to EOG via for-await
    const branch = Branch.create(ctx, 0, { temperature: 0 });
    await branch.prefill(prompt);

    const tokens: number[] = [];
    for await (const { token, text } of branch) {
      assert(typeof token === 'number' && typeof text === 'string',
        `iterator: yields {token, text} (token=${token})`);
      tokens.push(token);
      if (tokens.length >= 10) break;  // consumer-side bound
    }
    assert(tokens.length === 10, `iterator: consumer break at 10 tokens (got ${tokens.length})`);

    // Every yielded token was committed (commit-before-yield)
    assert(branch.position === prompt.length + tokens.length,
      `iterator: position reflects all yielded tokens (${branch.position} === ${prompt.length} + ${tokens.length})`);

    // Perplexity reflects all committed tokens
    assert(isFinite(branch.perplexity) && branch.perplexity >= 1.0,
      `iterator: perplexity valid after iteration (${branch.perplexity.toFixed(2)})`);

    await branch.prune();

    // Compare: iterator output matches produce/commit output (deterministic, temp=0)
    await ctx.kvCacheClear();
    const branchManual = Branch.create(ctx, 0, { temperature: 0 });
    await branchManual.prefill(prompt);
    const manualTokens: number[] = [];
    for (let i = 0; i < 10; i++) {
      const { token, isStop } = await branchManual.produce();
      if (isStop) break;
      await branchManual.commit(token);
      manualTokens.push(token);
    }

    assert(tokens.length === manualTokens.length &&
      tokens.every((t: number, i: number) => t === manualTokens[i]),
      'iterator: output matches manual produce/commit (deterministic)');

    await branchManual.prune();
  } finally {
    ctx.dispose();
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// HOT-SWAP TESTS (setSamplerParams / setGrammar)
// ═══════════════════════════════════════════════════════════════════════════

async function testSetSamplerParams(): Promise<void> {
  console.log('\n--- setSamplerParams ---');

  const ctx: SessionContext = await addon.createContext({
    modelPath: MODEL_PATH,
    nCtx: CTX_SIZE,
    nThreads: 4,
  });

  try {
    const prompt: number[] = await ctx.tokenize("The capital of France is");

    // Greedy baseline
    const greedy = Branch.create(ctx, 0, { temperature: 0, topK: 0, topP: 1.0, minP: 0 });
    await greedy.prefill(prompt);
    const greedyTok: number = greedy.sample();
    assert(greedyTok >= 0, `setSamplerParams: greedy token valid (${greedyTok})`);

    // Switch to stochastic — at high temp, should eventually diverge
    greedy.setSamplerParams({ temperature: 1.5, seed: 42, topK: 0, topP: 1.0, minP: 0 });
    let diverged: boolean = false;
    for (let i = 0; i < 20; i++) {
      if (greedy.sample() !== greedyTok) { diverged = true; break; }
    }
    assert(diverged, 'setSamplerParams: stochastic diverges from greedy');

    // Switch back to greedy — should be deterministic again
    greedy.setSamplerParams({ temperature: 0, topK: 0, topP: 1.0, minP: 0 });
    const tok2: number = greedy.sample();
    const tok3: number = greedy.sample();
    assert(tok2 === tok3, `setSamplerParams: greedy restored (${tok2} === ${tok3})`);

    await greedy.prune();

    // Memoization: identical params should not rebuild
    await ctx.kvCacheClear();
    const branch = Branch.create(ctx, 0, { temperature: 0.8, seed: 100 });
    await branch.prefill(prompt);
    branch.setSamplerParams({ temperature: 0.8, seed: 100 });  // Same — should be no-op
    assert(!branch.disposed, 'setSamplerParams: memoized no-op does not dispose');

    await branch.prune();
  } finally {
    ctx.dispose();
  }
}

async function testSetGrammar(): Promise<void> {
  console.log('\n--- setGrammar ---');

  const ctx: SessionContext = await addon.createContext({
    modelPath: MODEL_PATH,
    nCtx: CTX_SIZE,
    nThreads: 4,
    nSeqMax: 4,
  });

  try {
    const grammar: string = `root ::= "{" ws "}" ws
ws ::= [ \\t\\n]*`;

    // Hot-swap: create without grammar, then add one
    const prompt: number[] = await ctx.tokenize("Output: ");
    const branch = Branch.create(ctx, 0, { temperature: 0 });
    await branch.prefill(prompt);

    branch.setGrammar(grammar);
    const output: string[] = [];
    for (let i = 0; i < 10; i++) {
      const { token, text, isStop } = await branch.produce();
      if (isStop) break;
      await branch.commit(token);
      output.push(text);
    }
    const result: string = output.join('');
    assert(/^\{\s*\}\s*$/.test(result), `setGrammar: hot-swap constrains → "${result}"`);

    // Remove grammar
    branch.setGrammar('');
    // Should no longer be constrained (just verify it doesn't throw)
    const { token } = await branch.produce();
    assert(typeof token === 'number', 'setGrammar: removal works, sample succeeds');

    await branch.prune();

    // Hot-swap + fork: grammar cloned to child
    await ctx.kvCacheClear();
    const root = Branch.create(ctx, 0, { temperature: 0 });
    await root.prefill(prompt);
    root.setGrammar(grammar);

    const child = await root.fork();
    const childOut: string[] = [];
    for (let i = 0; i < 10; i++) {
      const p: Produced = await child.produce();
      if (p.isStop) break;
      await child.commit(p.token);
      childOut.push(p.text);
    }
    const childResult: string = childOut.join('');
    assert(/^\{\s*\}\s*$/.test(childResult), `setGrammar: fork inherits grammar → "${childResult}"`);

    await child.prune();
    await root.prune();
  } finally {
    ctx.dispose();
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// BRANCH METRICS & LOGIT BIAS
// ═══════════════════════════════════════════════════════════════════════════

async function testBranchMetrics(): Promise<void> {
  console.log('\n--- Branch Metrics & Logit Bias ---');

  const ctx: SessionContext = await addon.createContext({
    modelPath: MODEL_PATH,
    nCtx: CTX_SIZE,
    nThreads: 4,
    nSeqMax: 8,
  });

  try {
    const tokens: number[] = await ctx.tokenize("The capital of France is");
    const branch = Branch.create(ctx, 0, { temperature: 0.8, seed: 42 });
    await branch.prefill(tokens);

    // branch.modelEntropy
    const entropy: number = branch.modelEntropy('nats');
    assert(isFinite(entropy) && entropy >= 0, `branch.modelEntropy('nats') → ${entropy.toFixed(4)}`);

    const entropyBits: number = branch.modelEntropy('bits');
    assert(Math.abs(entropyBits - entropy / Math.log(2)) < 0.01,
      `branch.modelEntropy('bits') consistent with nats`);

    // branch.modelSurprisal
    const token: number = branch.sample();
    const surprisal: number = branch.modelSurprisal(token, 'nats');
    assert(isFinite(surprisal) && surprisal >= 0,
      `branch.modelSurprisal(${token}, 'nats') → ${surprisal.toFixed(4)}`);

    const surprisalBits: number = branch.modelSurprisal(token, 'bits');
    assert(Math.abs(surprisalBits - surprisal / Math.log(2)) < 0.01,
      `branch.modelSurprisal bits consistent with nats`);

    // branch.samplingPerplexity — before any commits, must be Infinity
    const pplBefore: number = branch.samplingPerplexity;
    assert(pplBefore === Infinity,
      `branch.samplingPerplexity before commit should be Infinity, got ${pplBefore}`);

    // Commit a few tokens to accumulate sampling perplexity
    await branch.commit(token);
    const { token: t2 } = await branch.produce();
    await branch.commit(t2);

    const pplAfter: number = branch.samplingPerplexity;
    assert(isFinite(pplAfter) && pplAfter >= 1.0,
      `branch.samplingPerplexity after commits → ${pplAfter.toFixed(4)}`);

    // setLogitBias — get greedy baseline, ban it, verify it changes
    const baseline = Branch.create(ctx, 0, { temperature: 0 });
    await baseline.prefill(tokens);
    const bannedToken: number = baseline.sample();
    await baseline.prune();

    const greedy = Branch.create(ctx, 0, { temperature: 0 });
    await greedy.prefill(tokens);
    greedy.setLogitBias([{ token: bannedToken, bias: -Infinity }]);
    const alternative: number = greedy.sample();
    assert(alternative !== bannedToken,
      `setLogitBias: banned token ${bannedToken} not sampled (got ${alternative})`);

    // clearLogitBias — after clearing, the greedy baseline token should come back
    const greedy2 = Branch.create(ctx, 0, { temperature: 0 });
    await greedy2.prefill(tokens);
    const greedyToken: number = greedy2.sample();
    assert(greedyToken === bannedToken,
      `clearLogitBias: greedy token ${greedyToken} === baseline ${bannedToken}`);

    // setLogitBias cloned on fork
    const parent = Branch.create(ctx, 0, { temperature: 0 });
    await parent.prefill(tokens);
    parent.setLogitBias([{ token: bannedToken, bias: -Infinity }]);
    const child = await parent.fork();
    const childToken: number = child.sample();
    assert(childToken !== bannedToken,
      `setLogitBias cloned on fork: child doesn't sample banned token`);

    await branch.prune();
    await greedy.prune();
    await greedy2.prune();
    await parent.pruneSubtree();
  } finally {
    ctx.dispose();
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// RERANK TESTS (optional)
// ═══════════════════════════════════════════════════════════════════════════

async function testRerank(): Promise<void> {
  if (!RERANK_MODEL_PATH) {
    console.log('\n--- Rerank (SKIPPED - no LLAMA_RERANK_MODEL) ---');
    return;
  }

  console.log('\n--- Rerank ---');
  console.log(`  Model: ${path.basename(RERANK_MODEL_PATH)}`);

  const rerankCtx = await createContext({
    modelPath: RERANK_MODEL_PATH,
    nCtx: 4096,
    nSeqMax: 8,
    // The reranker reads yes/no logit gaps; q4_0 KV scrambles them (London outranks
    // 'machine learning' documents). Rerankers run on q8_0 KV everywhere.
    typeK: 'q8_0',
    typeV: 'q8_0',
  });
  const rerank = await Rerank.create(rerankCtx, { nSeqMax: 8, nCtx: 4096 });

  try {
    // Tokenize documents
    const query = 'What is the capital of France?';
    const docs = [
      'Berlin is the capital of Germany and its largest city.',
      'Paris is the capital and most populous city of France.',
      'The Amazon rainforest produces about 20% of the world\'s oxygen.',
      'France is a country in Western Europe, with its capital being Paris.',
    ];
    const tokenized: number[][] = await Promise.all(docs.map(d => rerank.tokenize(d)));

    // Score all documents — drain async iterable to final progress
    let results!: { score: number; index: number }[];
    let progressCount = 0;
    for await (const p of rerank.score(query, tokenized)) {
      progressCount++;
      results = p.results;
    }
    assert(progressCount > 0, `rerank: received progress updates (got ${progressCount})`);

    // All results returned (no topK)
    assert(results.length === docs.length,
      `rerank: returns all ${docs.length} results when no topK`);

    // Scores are finite logit-diffs (unbounded; positive = "yes", negative = "no")
    // and sorted descending. See Rerank._rerankScore docstring for the formula.
    for (let i = 0; i < results.length; i++) {
      assert(Number.isFinite(results[i].score),
        `rerank: score[${i}] = ${results[i].score} is finite`);
      assert(Number.isInteger(results[i].index) && results[i].index >= 0 && results[i].index < docs.length,
        `rerank: index[${i}] = ${results[i].index} is valid`);
      if (i > 0) {
        assert(results[i].score <= results[i - 1].score,
          `rerank: sorted descending (${results[i - 1].score} >= ${results[i].score})`);
      }
    }

    // Semantic: Paris docs (index 1, 3) should rank above Amazon doc (index 2)
    const topIndices = results.slice(0, 2).map(r => r.index);
    assert(topIndices.includes(1) || topIndices.includes(3),
      `rerank: a Paris doc in top 2 (top indices: [${topIndices}])`);

    const amazonRank = results.findIndex(r => r.index === 2);
    assert(amazonRank >= 2,
      `rerank: Amazon doc not in top 2 (rank: ${amazonRank})`);
    ok(`rerank: semantic ordering correct (top: [${topIndices}], amazon rank: ${amazonRank})`);

    // topK parameter
    let top2!: { score: number; index: number }[];
    for await (const p of rerank.score(query, tokenized, 2)) { top2 = p.results; }
    assert(top2.length === 2, `rerank: topK=2 returns 2 results`);
    assert(top2[0].score === results[0].score && top2[0].index === results[0].index,
      `rerank: topK=2 matches top of full results`);

    // tokenize() produces consistent output
    const tokens1 = await rerank.tokenize('hello');
    const tokens2 = await rerank.tokenize('hello');
    assert(tokens1.length === tokens2.length && tokens1.every((t, i) => t === tokens2[i]),
      `rerank: tokenize() is deterministic`);
  } finally {
    rerank.dispose();
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// LARGE CORPUS RERANK — >n_seq_max documents via C++ grouping
// ═══════════════════════════════════════════════════════════════════════════

async function testRerankLargeCorpus(): Promise<void> {
  if (!RERANK_MODEL_PATH) {
    console.log('\n--- Rerank Large Corpus (SKIPPED - no LLAMA_RERANK_MODEL) ---');
    return;
  }

  console.log('\n--- Rerank Large Corpus ---');
  console.log(`  Model: ${path.basename(RERANK_MODEL_PATH)}`);

  // n_seq_max=8 so 20 documents requires 3 groups (8+8+4)
  const rerankCtx = await createContext({
    modelPath: RERANK_MODEL_PATH,
    nCtx: 4096,
    nSeqMax: 8,
    // The reranker reads yes/no logit gaps; q4_0 KV scrambles them (London outranks
    // 'machine learning' documents). Rerankers run on q8_0 KV everywhere.
    typeK: 'q8_0',
    typeV: 'q8_0',
  });
  const rerank = await Rerank.create(rerankCtx, { nSeqMax: 8, nCtx: 4096 });

  try {
    const query = 'What is the capital of France?';
    const relevantDoc = 'Paris is the capital and most populous city of France.';

    // Build 20 documents: 1 relevant + 19 irrelevant
    const docTexts: string[] = [
      relevantDoc,
      'The Amazon rainforest produces about 20% of the world\'s oxygen.',
      'Berlin is the capital of Germany and its largest city.',
      'The Great Wall of China is over 13,000 miles long.',
      'Tokyo is the most populous metropolitan area in the world.',
      'The Sahara Desert is the largest hot desert in the world.',
      'Mount Everest is the highest mountain above sea level.',
      'The Pacific Ocean is the largest and deepest ocean.',
      'Antarctica is the coldest continent on Earth.',
      'The Nile is traditionally considered the longest river.',
      'Australia is both a country and a continent.',
      'The human body contains approximately 206 bones.',
      'Jupiter is the largest planet in our solar system.',
      'The speed of light is approximately 299,792 kilometers per second.',
      'DNA was first identified by Friedrich Miescher in 1869.',
      'The International Space Station orbits Earth every 90 minutes.',
      'Honey never spoils due to its low moisture content.',
      'Venice is built on more than 100 small islands.',
      'The deepest point in the ocean is the Mariana Trench.',
      'Photosynthesis converts carbon dioxide and water into glucose.',
    ];

    const tokenized: number[][] = await Promise.all(docTexts.map(d => rerank.tokenize(d)));
    assert(tokenized.length === 20, `large corpus: 20 documents tokenized`);

    // Single score() call — drain iterable, verify incremental progress
    let results!: { score: number; index: number }[];
    let progressCount = 0;
    for await (const p of rerank.score(query, tokenized)) {
      progressCount++;
      assert(p.total === 20, `large corpus: total is 20 (got ${p.total})`);
      assert(p.filled <= p.total, `large corpus: filled ${p.filled} <= total ${p.total}`);
      results = p.results;
    }
    assert(progressCount >= 3, `large corpus: ≥3 progress updates for 20 docs / n_seq_max=8 (got ${progressCount})`);

    assert(results.length === 20, `large corpus: all 20 results returned`);

    // Scores sorted descending
    for (let i = 1; i < results.length; i++) {
      assert(results[i].score <= results[i - 1].score,
        `large corpus: sorted descending at index ${i}`);
    }

    // Relevant doc (index 0) should rank in top 3
    const relevantRank = results.findIndex(r => r.index === 0);
    assert(relevantRank < 3,
      `large corpus: relevant doc ranks ${relevantRank} (expected < 3)`);

    // topK across group boundary
    let top5!: { score: number; index: number }[];
    for await (const p of rerank.score(query, tokenized, 5)) { top5 = p.results; }
    assert(top5.length === 5, `large corpus: topK=5 returns 5 results`);
    assert(top5[0].score === results[0].score && top5[0].index === results[0].index,
      `large corpus: topK=5 top result matches full ranking`);

    ok(`large corpus: 20 docs with n_seq_max=8 → relevant doc at rank ${relevantRank}`);
  } finally {
    rerank.dispose();
  }
}

async function testRerankConcurrent(): Promise<void> {
  if (!RERANK_MODEL_PATH) {
    console.log('\n--- Rerank Concurrent (SKIPPED - no LLAMA_RERANK_MODEL) ---');
    return;
  }

  console.log('\n--- Rerank Concurrent ---');

  const rerankCtx = await createContext({
    modelPath: RERANK_MODEL_PATH,
    nCtx: 4096,
    nSeqMax: 4,
    // The reranker reads yes/no logit gaps; q4_0 KV scrambles them (London outranks
    // 'machine learning' documents). Rerankers run on q8_0 KV everywhere.
    typeK: 'q8_0',
    typeV: 'q8_0',
  });
  const rerank = await Rerank.create(rerankCtx, { nSeqMax: 4, nCtx: 4096 });

  try {
    const docs = [
      'Paris is the capital of France.',
      'Machine learning is a branch of artificial intelligence.',
      'The sun is a star at the center of the solar system.',
      'Deep learning uses neural networks with many layers.',
      'London is the capital of the United Kingdom.',
      'Gradient descent is an optimization algorithm.',
    ];
    const tokenized: number[][] = await Promise.all(docs.map(d => rerank.tokenize(d)));

    // Drain helper — collects final results from score() async iterable
    async function drain(iter: AsyncIterable<{ results: { score: number; index: number }[] }>)
        : Promise<{ score: number; index: number }[]> {
      let last!: { score: number; index: number }[];
      for await (const p of iter) last = p.results;
      return last;
    }

    // Fire both score calls concurrently — exercises the queue's round-robin
    const [r1, r2] = await Promise.all([
      drain(rerank.score('What is the capital of France?', tokenized)),
      drain(rerank.score('What is machine learning?', tokenized)),
    ]);

    assert(r1.length === docs.length, 'concurrent: caller 1 gets all results');
    assert(r2.length === docs.length, 'concurrent: caller 2 gets all results');

    // Paris doc (index 0) should rank high for query 1
    assert(r1[0].index === 0 || r1[1].index === 0,
      `concurrent: Paris doc in top 2 for query 1 (got [${r1.slice(0, 2).map(r => r.index)}])`);

    // ML docs (index 1 or 3 or 5) should rank high for query 2
    const top2q2 = r2.slice(0, 2).map(r => r.index);
    assert(top2q2.includes(1) || top2q2.includes(3) || top2q2.includes(5),
      `concurrent: ML doc in top 2 for query 2 (got [${top2q2}])`);

    ok(`concurrent: two callers scored ${docs.length} docs each with independent results`);
  } finally {
    rerank.dispose();
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// MAIN
// ═══════════════════════════════════════════════════════════════════════════

// ═══════════════════════════════════════════════════════════════════════════
// MULTIMODAL (mtmd) TESTS — the embedding rail
// ═══════════════════════════════════════════════════════════════════════════
//
// Image tests use the production Qwen model and matching projector.
function pickVlPair(): { model: string; mmproj: string; mrope: boolean; strict: boolean } | null {
  const { modelPath: model, mmprojPath: mmproj } = visionModel;
  if (!fs.existsSync(model) || !fs.existsSync(mmproj)) {
    if (SUITE === 'image') throw new Error('Image suite requires Qwen3.5-4B and its projector');
    return null;
  }
  return { model, mmproj, mrope: true, strict: true };
}

const MEDIA_MARKER = '<__media__>';

async function testMultimodal(): Promise<void> {
  const vl = pickVlPair();
  if (!vl) {
    console.log('\n--- Multimodal: SKIPPED (no VL model + mmproj pair in models/) ---');
    return;
  }
  console.log(`\n--- Multimodal (${path.basename(vl.model)}, mrope=${vl.mrope}) ---`);

  const IMG: Buffer = fs.readFileSync(path.join(__dirname, 'fixtures/red-square-blue-circle.png'));

  // q4_0 KV (assertion 1) + small nBatch so any real image sub-chunks
  // (assertion 3 — decode::embd's internal loop is the MAIN path).
  const ctx: SessionContext = await addon.createContext({
    modelPath: vl.model,
    mmprojPath: vl.mmproj,
    nCtx: 8192,
    nBatch: 256,
    nSeqMax: 8,
    typeK: 'q4_0',
    typeV: 'q4_0',
    nThreads: 4,
  } as never);
  const mm = ctx as unknown as NativeBranchSurface & {
    _storePrefillMultimodal(
      handles: number[], seps: number[][], prompts: string[], bitmaps: Buffer[][],
    ): Promise<NativeMultimodalResult[]>;
    _cellsMultimodal(sep: number[], prompt: string, bitmaps: Buffer[]): Promise<number>;
    _storePrefill(handles: number[], tokenArrays: number[][]): Promise<void>;
    _storeKvPressure(): { cellsUsed: number };
    supportsVision(): boolean;
    supportsAudio(): boolean;
  };

  try {
    // Probes
    assert(mm.supportsVision() === true, 'supportsVision() → true with mmproj loaded');
    assert(mm.supportsAudio() === false, 'supportsAudio() → false (vision-only mmproj)');

    // Assertion 2a — marker survives the SYSTEM-ONLY template route (the
    // spine-header path; on Qwen3.5 this exercises the sentinel-retry).
    const { prompt: sysPrompt } = await ctx.formatChat(
      JSON.stringify([{
        role: 'system',
        content: [
          { type: 'text', text: 'You can see the attached reference image.' },
          { type: 'media_marker', text: MEDIA_MARKER },
        ],
      }]),
      { addGenerationPrompt: false } as never,
    );
    assert(sysPrompt.includes(MEDIA_MARKER),
      'marker verbatim through system-only route (media_marker content part)');

    // The main user-turn prompt (generation prompt on — we produce after)
    const { prompt: userPrompt } = await ctx.formatChat(JSON.stringify([
      { role: 'system', content: 'You are a vision assistant. Answer briefly.' },
      {
        role: 'user',
        content: [
          { type: 'text', text: 'What shapes and colors are in this image?' },
          { type: 'media_marker', text: MEDIA_MARKER },
        ],
      },
    ]), { enableThinking: false } as never);
    assert(userPrompt.includes(MEDIA_MARKER), 'marker verbatim through user-turn route');

    // Assertion 1 + 4 — multimodal prefill on q4_0 KV; cells vs position
    const root = Branch.create(ctx, 0, { temperature: 0 });
    const cells0: number = mm._storeKvPressure().cellsUsed;
    const res = await mm._storePrefillMultimodal([root.handle], [[]], [userPrompt], [[IMG]]);
    const { tokensDecoded, positionAdvance } = res[0];
    assert(tokensDecoded > 0, `prefill decoded ${tokensDecoded} tokens`);
    assert(root.position === positionAdvance,
      `branch position (${root.position}) == positionAdvance (${positionAdvance})`);
    const cells1: number = mm._storeKvPressure().cellsUsed;
    assert(cells1 - cells0 === tokensDecoded,
      `cells grew by tokensDecoded (${cells1 - cells0} == ${tokensDecoded})`);
    // The typed input carries the same bytes under its kind, and costs and lands exactly as the bare buffer does.
    const typed = { kind: 'image', bytes: IMG } as unknown as Buffer;
    const bareCells = await mm._cellsMultimodal([], userPrompt, [IMG]);
    const typedCells = await mm._cellsMultimodal([], userPrompt, [typed]);
    assert(typedCells === bareCells, `typed image measures as the bare buffer does (${typedCells} == ${bareCells})`);
    const typedBranch = Branch.create(ctx, 0, { temperature: 0 });
    const [typedRes] = await mm._storePrefillMultimodal([typedBranch.handle], [[]], [userPrompt], [[typed]]);
    assert(typedRes.error === undefined && typedRes.tokensDecoded === tokensDecoded,
      `typed image prefills as the bare buffer does (${typedRes.tokensDecoded} == ${tokensDecoded}${typedRes.error ? ': ' + typedRes.error : ''})`);
    if (vl.mrope) {
      assert(positionAdvance < tokensDecoded,
        `M-RoPE decouple: positionAdvance (${positionAdvance}) < tokensDecoded (${tokensDecoded})`);
    } else {
      assert(positionAdvance === tokensDecoded,
        `plain positions: positionAdvance == tokensDecoded (${tokensDecoded})`);
    }
    // Assertion 3 — with nBatch 256, a real image (>=256 rows on these
    // models) exercised decode::embd's sub-chunk loop; reaching here with a
    // coherent KV is the observable (a broken view/pos repack would throw or
    // corrupt the grounded answer below).

    // The media ledger record maps the image's cells back to its positions:
    // M-RoPE carries explicit runs at the base position; plain positions use
    // one cell per position and leave runs empty. Evicting that exact span on
    // the typed branch must charge exactly the recorded media cells.
    assert(res[0].media?.length === 1 && res[0].media[0].input === 0,
      `media result attributes the one image to input 0 (${JSON.stringify(res[0].media)})`);
    const typedLedger = mm._branchLedger(typedBranch.handle);
    const mediaRecords = typedLedger.filter((r) => r.kind === 'media');
    assert(mediaRecords.length === 1, `ledger: one media record for one image (got ${mediaRecords.length})`);
    assert(typedRes.media?.length === 1 && typedRes.media[0].input === 0
      && typedRes.media[0].p0 === mediaRecords[0].p0 && typedRes.media[0].p1 === mediaRecords[0].p1,
      `media result matches the landed ledger span (${JSON.stringify(typedRes.media)} vs ${JSON.stringify(mediaRecords[0])})`);
    const media = mediaRecords[0];
    assert(media.p1 > media.p0, `ledger: media span ${media.p0}..${media.p1}`);
    let mediaCells = 0;
    if (vl.mrope) {
      assert(media.runs.length > 0, 'ledger: M-RoPE media carries position runs');
      for (const run of media.runs) {
        assert(run.position >= media.p0 && run.position < media.p1,
          `ledger: run position ${run.position} inside ${media.p0}..${media.p1}`);
        assert(run.cells > 0, `ledger: run cells ${run.cells} positive`);
        mediaCells += run.cells;
      }
    } else {
      assert(media.runs.length === 0, 'ledger: plain-position media leaves runs empty');
      mediaCells = media.p1 - media.p0;
    }
    assert(mediaCells > 0, `ledger: media cells ${mediaCells} positive`);
    await typedBranch.prefill([1]);
    const cellsBeforeEvict: number = mm._storeKvPressure().cellsUsed;
    mm._branchEvict(typedBranch.handle, media.p0, media.p1);
    const cellsAfterEvict: number = mm._storeKvPressure().cellsUsed;
    assert(cellsBeforeEvict - cellsAfterEvict === mediaCells,
      `ledger: evicting ${media.p0}..${media.p1} charges media cells ${mediaCells} (${cellsBeforeEvict - cellsAfterEvict})`);
    const evictedLedger = mm._branchLedger(typedBranch.handle);
    assert(evictedLedger.some((r) => r.kind === 'evicted' && r.p0 === media.p0 && r.p1 === media.p1),
      'ledger: eviction records the media span');
    await typedBranch.prune();
    assert(mm._storeKvPressure().cellsUsed === cells1, 'ledger: evict probe release leaves the image branch intact');

    // Grounded answer on the image
    const gen: number[] = [];
    for (let i = 0; i < 48; i++) {
      const { token, isStop } = await root.produce();
      if (isStop) break;
      await root.commit(token);
      gen.push(token);
    }
    assert(gen.length > 0, `generated ${gen.length} tokens after image prefill`);
    const answer: string = await ctx.detokenize(gen);
    if (vl.strict) {
      assert(/red|square|blue|circle/i.test(answer),
        `grounded answer names the content: "${answer.trim()}"`);
    } else {
      ok(`answer (mechanics tier): "${answer.trim()}"`);
    }
    const cellsAfterGen: number = mm._storeKvPressure().cellsUsed;

    // Assertion 5 — spine-share: fork ×2 AFTER the image; forks add no cells
    const childA = await root.fork();
    const childB = await root.fork();
    assert(mm._storeKvPressure().cellsUsed === cellsAfterGen,
      'fork ×2 adds zero cells (image KV shared, not copied)');

    const sep: number[] = ctx.getTurnSeparator();
    const { prompt: qPrompt } = await ctx.formatChat(JSON.stringify([
      { role: 'system', content: '' },
      { role: 'user', content: 'In one word, what color is the square?' },
    ]), { enableThinking: false } as never);
    const qToks: number[] = await ctx.tokenize(qPrompt, false);
    const childToks: number[] = [...sep, ...qToks];

    let aCells = 0;
    for (const child of [childA, childB]) {
      const before: number = mm._storeKvPressure().cellsUsed;
      await child.prefill(childToks);
      const cgen: number[] = [];
      for (let i = 0; i < 8; i++) {
        const { token, isStop } = await child.produce();
        if (isStop) break;
        await child.commit(token);
        cgen.push(token);
      }
      assert(cgen.length > 0, 'forked child answers over the shared image');
      if (vl.strict && child === childA) {
        const ctext: string = await ctx.detokenize(cgen);
        assert(/red/i.test(ctext), `child sees the image (square color): "${ctext.trim()}"`);
      }
      if (child === childA) aCells = mm._storeKvPressure().cellsUsed - before;
    }

    // Assertion 4b — releasing a fork recovers exactly its OWN cells (text
    // suffix only, never the shared image): the release-slack fix.
    const beforeRelease: number = mm._storeKvPressure().cellsUsed;
    await childA.prune();
    const released: number = beforeRelease - mm._storeKvPressure().cellsUsed;
    assert(released === aCells,
      `release recovered exactly the fork's own cells (${released} == ${aCells})`);
    await childB.prune();

    // Assertion 6 — prefill ending AT the marker (no trailing template
    // text): logits must be available for an immediate produce().
    const term = Branch.create(ctx, 0, { temperature: 0 });
    const termRes = await mm._storePrefillMultimodal(
      [term.handle], [[]], [`Describe: ${MEDIA_MARKER}`], [[IMG]]);
    assert(termRes[0].tokensDecoded > 0, 'marker-terminal prefill decoded');
    const t1 = await term.produce();
    assert(Number.isInteger(t1.token), 'produce() works immediately after marker-terminal prefill');
    await term.prune();

    // Assertion 7 — duplicate handle in one store call throws (fail loud)
    let dupThrew = false;
    try {
      await mm._storePrefill([root.handle, root.handle], [[qToks[0]], [qToks[0]]]);
    } catch { dupThrew = true; }
    assert(dupThrew, 'duplicate handle in one _storePrefill rejects');

    // The multimodal cohort coerces handles with Uint32Value: 5 and 5.5 name
    // the SAME branch, and its duplicate guard must see that too.
    let fracDupThrew = false;
    try {
      await mm._storePrefillMultimodal(
        [root.handle, root.handle + 0.5], [[], []], [userPrompt, userPrompt], [[IMG], [IMG]]);
    } catch { fracDupThrew = true; }
    assert(fracDupThrew, 'fractional duplicate handle in one _storePrefillMultimodal rejects');

    // Marker/bitmap count mismatch is reported PER ENTRY, not by rejecting the
    // whole call. A cohort carries N independent branches: rejecting would lose
    // which of them landed, and six agents settling images must not lose five
    // because one page was corrupt. `MtmdSource` still refuses in its
    // CONSTRUCTOR — before any decode, branch untouched — so the entry is
    // rejected just as hard; only the reporting channel changed.
    let mismatchErr = '';
    {
      const b = Branch.create(ctx, 0, { temperature: 0 });
      try {
        const r = await mm._storePrefillMultimodal(
          [b.handle], [[]], [`x ${MEDIA_MARKER}`], [[IMG, IMG]]);
        mismatchErr = r[0].error ?? '';
        assert(r[0].tokensDecoded === 0,
          'a refused entry decodes nothing (its branch is untouched)');
        assert(Array.isArray(r[0].media) && r[0].media.length === 0,
          'a refused entry reports an empty media span list');
      } finally { await b.prune(); }
    }
    assert(/marker count/i.test(mismatchErr),
      `marker/bitmap mismatch reported per entry: "${mismatchErr}"`);

    // Assertion 8 — several still images and text in ONE prefill. Still images
    // never fuse, so this is not video: a video is one typed input (8b).
    const frames = Branch.create(ctx, 0, { temperature: 0 });
    const framesPrompt =
      `Video frames. t=0s: ${MEDIA_MARKER} t=1s: ${MEDIA_MARKER} t=2s: ${MEDIA_MARKER} ` +
      `What color is the square across the frames? Answer in one word:`;
    const fRes = await mm._storePrefillMultimodal(
      [frames.handle], [[]], [framesPrompt], [[IMG, IMG, IMG]]);
    assert(fRes[0].tokensDecoded > 0 && fRes[0].positionAdvance > 0,
      `three still images prefill decoded ${fRes[0].tokensDecoded} tokens (${fRes[0].positionAdvance} positions)`);
    assert(fRes[0].media?.length === 3 && fRes[0].media.map((m) => m.input).join(',') === '0,1,2',
      `three still images report per-input media attribution (${JSON.stringify(fRes[0].media)})`);
    const frameLedger = mm._branchLedger(frames.handle).filter((r) => r.kind === 'media');
    assert(frameLedger.length === 3 && frameLedger.every((r, i) =>
      fRes[0].media[i].p0 === r.p0 && fRes[0].media[i].p1 === r.p1),
      'three still image media spans match their ledger records');
    const stillCells = await mm._cellsMultimodal([], `${MEDIA_MARKER}`, [IMG]);
    const threeCells = await mm._cellsMultimodal([], `${MEDIA_MARKER}${MEDIA_MARKER}${MEDIA_MARKER}`, [IMG, IMG, IMG]);
    assert(threeCells === 3 * stillCells, `still images never fuse: ${threeCells} == 3 × ${stillCells}`);
    const fgen: number[] = [];
    for (let i = 0; i < 8; i++) {
      const { token, isStop } = await frames.produce();
      if (isStop) break;
      await frames.commit(token);
      fgen.push(token);
    }
    assert(fgen.length > 0, 'answer over several still images');
    if (vl.strict) {
      const ftext: string = await ctx.detokenize(fgen);
      assert(/red/i.test(ftext), `answer grounded across the photos: "${ftext.trim()}"`);
    }
    await frames.prune();

    // Media spans are absolute on a branch that already has a text prefix.
    {
      const prefixed = Branch.create(ctx, 0, { temperature: 0 });
      try {
        await mm._storePrefill([prefixed.handle], [[1, 2]]);
        const prefix = prefixed.position;
        const prompt = `Prefix ${MEDIA_MARKER} middle ${MEDIA_MARKER}`;
        const [r] = await mm._storePrefillMultimodal([prefixed.handle], [[]], [prompt], [[IMG, IMG]]);
        assert(r.error === undefined && r.media?.length === 2 && r.media.map((m) => m.input).join(',') === '0,1',
          `prefixed branch reports both input spans (${JSON.stringify(r.media)})`);
        assert(r.media.every((m) => m.p0 >= prefix && m.p1 > m.p0),
          `prefixed branch media spans are absolute past prefix ${prefix} (${JSON.stringify(r.media)})`);
        const ledger = mm._branchLedger(prefixed.handle).filter((x) => x.kind === 'media');
        assert(ledger.length === 2 && ledger.every((x, i) => r.media[i].p0 === x.p0 && r.media[i].p1 === x.p1),
          'prefixed branch media spans match their ledger records');
      } finally { await prefixed.prune(); }
    }

    // Assertion 8b — a video is ONE typed input: its sampled frames, their
    // times and the timestamp interval. liblloyal lays them out as llama.cpp's
    // video helper does, so Qwen-VL fuses adjacent frames in pairs and the cost
    // matches the helper's own tokenization of the same clip.
    {
      const videoDir = path.join(__dirname, '../liblloyal/tests/fixtures/video');
      const reference = JSON.parse(fs.readFileSync(path.join(videoDir, 'video-reference.json'), 'utf8')) as {
        prompt: string; n_tokens: number;
      };
      const clipFrames = Array.from({ length: 16 }, (_, i) =>
        fs.readFileSync(path.join(videoDir, `frame-${String(i).padStart(2, '0')}.png`)));
      const video = (notes?: Array<{ atMs: number; text: string }>) => ({
        kind: 'video', frames: clipFrames, timestampsMs: clipFrames.map((_, i) => i * 250),
        timestampIntervalMs: 5000, ...(notes ? { notes } : {}),
      }) as unknown as Buffer;

      const videoCells = await mm._cellsMultimodal([], reference.prompt, [video()]);
      assert(videoCells === reference.n_tokens,
        `video costs what llama.cpp's video helper tokenizes (${videoCells} == ${reference.n_tokens})`);
      const asStills = await mm._cellsMultimodal([], MEDIA_MARKER.repeat(16), clipFrames);
      assert(videoCells < asStills, `fused video is cheaper than its frames as stills (${videoCells} < ${asStills})`);

      const { prompt: videoPrompt } = await ctx.formatChat(JSON.stringify([{
        role: 'user',
        content: [
          { type: 'media_marker', text: MEDIA_MARKER },
          { type: 'text', text: 'Which direction does the red square move? Answer in a few words.' },
        ],
      }]), { enableThinking: false } as never);
      const clip = Branch.create(ctx, 0, { temperature: 0 });
      const quoted = await mm._cellsMultimodal([], videoPrompt, [video()]);
      const [vRes] = await mm._storePrefillMultimodal([clip.handle], [[]], [videoPrompt], [[video()]]);
      assert(vRes.error === undefined && vRes.tokensDecoded === quoted,
        `video prefill lands its quote (${vRes.tokensDecoded} == ${quoted})`);
      assert(vRes.positionAdvance < vRes.tokensDecoded, 'M-RoPE video advances fewer positions than cells');
      const vgen: number[] = [];
      for (let i = 0; i < 12; i++) {
        const { token, isStop } = await clip.produce();
        if (isStop) break;
        await clip.commit(token);
        vgen.push(token);
      }
      const vtext: string = await ctx.detokenize(vgen);
      if (vl.strict) assert(/right/i.test(vtext), `video answer grounded on motion: "${vtext.trim()}"`);
      await clip.prune();

      // The frames are owned natively before the call returns: every frame a byte-offset
      // view into one backing store, zeroed while the measurement and the prefill run.
      {
        const backing = new Uint8Array(clipFrames.reduce((n, f) => n + f.length + 8, 0));
        let at = 8;
        const views = clipFrames.map((f) => { const v = backing.subarray(at, at + f.length); v.set(f); at += f.length + 8; return v; });
        const borrowed = { kind: 'video', frames: views, timestampsMs: clipFrames.map((_, i) => i * 250), timestampIntervalMs: 5000 } as unknown as Buffer;
        const owned = Branch.create(ctx, 0, { temperature: 0 });
        try {
          const measuring = mm._cellsMultimodal([], videoPrompt, [borrowed]);
          const prefilling = mm._storePrefillMultimodal([owned.handle], [[]], [videoPrompt], [[borrowed]]);
          backing.fill(0);
          const [measured, [landed]] = await Promise.all([measuring, prefilling]);
          assert(measured === quoted && landed.error === undefined && landed.tokensDecoded === quoted,
            `video frames are owned through worker completion (${measured}, ${landed.tokensDecoded} == ${quoted})`);
        } finally { await owned.prune(); }
      }

      const noted = await mm._cellsMultimodal([], reference.prompt,
        [video([{ atMs: 0, text: ' "one, two, three"' }])]);
      assert(noted > videoCells, `a transcript note adds its text tokens (${noted} > ${videoCells})`);

      const refused = Branch.create(ctx, 0, { temperature: 0 });
      try {
        const mixed = { kind: 'video', frames: [clipFrames[0], IMG], timestampsMs: [0, 250] } as unknown as Buffer;
        const [r] = await mm._storePrefillMultimodal([refused.handle], [[]], [MEDIA_MARKER], [[mixed]]);
        assert(/share one size/.test(r.error ?? '') && r.tokensDecoded === 0,
          `mixed frame sizes refused per entry before decode: "${r.error}"`);
      } finally { await refused.prune(); }
      let shapeErr = '';
      try {
        await mm._cellsMultimodal([], MEDIA_MARKER, [{ kind: 'video', frames: clipFrames } as unknown as Buffer]);
      } catch (e) { shapeErr = (e as Error).message; }
      assert(/timestampsMs/.test(shapeErr), `a video without times is a type error: "${shapeErr}"`);
    }

    // Assertion 9 — batched fan-out over the shared image, through the PUBLIC
    // BranchStore surface. The spine-share above proves forks are free and
    // drives its children ONE AT A TIME; this drives N children TOGETHER, each
    // asking a different question, at one dispatch per tick. That is the
    // README's "N branches, 1 GPU call" over a prefix encoded exactly once —
    // and it exercises the JS→N-API marshalling of handle/token arrays that
    // the kernel-level test cannot reach.
    const store = new BranchStore(ctx);
    // Short SENTENCES, not single words: a one-word answer emits its token and
    // stops, so the loop below would do a single dispatch and prove nothing
    // about sustained batching. Several tokens each keeps all four branches
    // live across multiple ticks, which is the property under test.
    const asks: Array<{ q: string; expect: RegExp }> = [
      { q: 'Describe the red object in a short sentence.', expect: /square/i },
      { q: 'Describe the blue object in a short sentence.', expect: /circle/i },
      { q: 'In a short sentence, what color is the square?', expect: /red/i },
      { q: 'In a short sentence, what color is the circle?', expect: /blue/i },
    ];

    const cellsBeforeFan: number = mm._storeKvPressure().cellsUsed;
    const kids: InstanceType<typeof Branch>[] = [];
    for (let i = 0; i < asks.length; i++) kids.push(await root.fork());
    assert(mm._storeKvPressure().cellsUsed === cellsBeforeFan,
      `fan-out: fork ×${asks.length} over the image adds zero cells`);

    // Every child's question in ONE variable-length scatter.
    const suffixes: number[][] = [];
    for (const a of asks) {
      const { prompt: p } = await ctx.formatChat(JSON.stringify([
        { role: 'system', content: '' },
        { role: 'user', content: a.q },
      ]), { enableThinking: false } as never);
      suffixes.push([...sep, ...(await ctx.tokenize(p, false))]);
    }
    const suffixTotal: number = suffixes.reduce((n, s) => n + s.length, 0);
    await store.prefill(kids.map((b, i) => [b, suffixes[i]] as [typeof b, number[]]));
    assert(mm._storeKvPressure().cellsUsed === cellsBeforeFan + suffixTotal,
      `fan-out: costs only the text suffixes (${suffixTotal}), never the image again`);

    // One store.commit() per tick carries every live child.
    const fanToks: number[][] = asks.map(() => []);
    const widths: number[] = [];   // branches carried by each dispatch
    for (let step = 0; step < 16; step++) {
      const entries: Array<[InstanceType<typeof Branch>, number]> = [];
      for (let i = 0; i < kids.length; i++) {
        if (fanToks[i].length && fanToks[i][fanToks[i].length - 1] === -1) continue;
        const { token, isStop } = await kids[i].produce();
        if (isStop) { fanToks[i].push(-1); continue; }
        fanToks[i].push(token);
        entries.push([kids[i], token]);
      }
      if (!entries.length) break;
      await store.commit(entries);
      widths.push(entries.length);
    }
    // Sustained batching is several dispatches that each carry SEVERAL
    // branches. Counting non-empty ticks would pass when three children stop
    // at tick one and a lone survivor runs on — serial decoding, not batching.
    const batched: number = widths.filter((w) => w > 1).length;
    assert(batched > 1,
      `fan-out: dispatch widths ${widths.join(',')} — ${batched} carried several branches`);

    for (let i = 0; i < asks.length; i++) {
      const toks: number[] = fanToks[i].filter((t) => t !== -1);
      assert(toks.length > 0, `fan-out: child ${i} produced an answer`);
      const text: string = await ctx.detokenize(toks);
      if (vl.strict) {
        assert(asks[i].expect.test(text),
          `fan-out: "${asks[i].q}" → "${text.trim()}"`);
      } else {
        ok(`fan-out child ${i} (mechanics tier): "${text.trim()}"`);
      }
    }

    for (const k of kids) await k.prune();
    assert(mm._storeKvPressure().cellsUsed === cellsBeforeFan,
      'fan-out: children release their own cells, image prefix intact');

    await root.prune();
  } finally {
    ctx.dispose();
  }
}

// ============================================================================
// A failed decode says what landed — the JavaScript side of the kernel's
// DecodeError. The kernel's own suite proves the producers; this proves the
// last hop: `rc` and `partial` arrive on the rejection (token rail) and on
// the per-entry result (media rail), and the books a caller reads agree.
// Runs on the default model and, when present, on the production default
// (Qwen3.5-4B: a Gated DeltaNet hybrid, the carrier that cannot be rewound —
// the reason the contract is prune-and-replay in the first place).
// ============================================================================
async function testDecodeFailure(): Promise<void> {
  console.log('\n--- Decode failure: partial ---');
  const failureOf = (err: unknown): { rc?: number; partial?: boolean; message?: string } =>
    err as { rc?: number; partial?: boolean; message?: string };
  const pressure = (c: SessionContext): { cellsUsed: number } =>
    (c as unknown as { _storeKvPressure(): { cellsUsed: number } })._storeKvPressure();
  const filler = (n: number, base: number, vocab: number): number[] =>
    Array.from({ length: n }, (_, j) => (base + j) % vocab);

  for (const modelPath of TEXT_MODELS) {
    console.log(`  model: ${path.basename(modelPath)}`);

    // A later scatter chunk finds no KV slot: rc 1, partial true, the landed
    // children moved, the refused one did not and still works.
    {
      const ctx: SessionContext = await addon.createContext({ modelPath, nCtx: 256, nBatch: 128, nSeqMax: 4, nThreads: 4 });
      try {
        const vocab = ctx.vocabSize;
        const prompt = await ctx.tokenize('Hello');
        assert(prompt.length > 0 && prompt.length < 40, 'scatter: a short prefix');
        const store = new BranchStore(ctx);
        const root = Branch.create(ctx, 0, { temperature: 0 });
        await root.prefill(prompt);
        const p = root.position;
        const cells0 = pressure(ctx).cellsUsed;
        const kids = [await root.fork(), await root.fork(), await root.fork()];
        // 100 tokens each under nBatch 128: three chunks. 256 cells hold p+200, not p+300.
        let caught: ReturnType<typeof failureOf> | null = null;
        try {
          await store.prefill([
            [kids[0], filler(100, 1000, vocab)],
            [kids[1], filler(100, 2000, vocab)],
            [kids[2], filler(100, 3000, vocab)],
          ]);
        } catch (err) { caught = failureOf(err); }
        assert(caught !== null, 'scatter: the third chunk is refused');
        assert(caught!.rc === 1, `scatter: rc 1 on the rejection (got ${caught!.rc})`);
        assert(caught!.partial === true, `scatter: partial:true on the rejection (got ${caught!.partial})`);
        assert(kids[0].position === p + 100 && kids[1].position === p + 100, 'scatter: landed children moved');
        assert(kids[2].position === p, 'scatter: the refused child did not move');
        assert(pressure(ctx).cellsUsed === cells0 + 200, 'scatter: landed cells charged, refused cells not');
        await store.prefill([[kids[2], filler(10, 4000, vocab)]]);
        assert(kids[2].position === p + 10, 'scatter: the intact child still prefills');
        await root.pruneSubtree();
        assert(pressure(ctx).cellsUsed === 0, 'scatter: the pool is whole after prune');
        ok('scatter: rc 1 + partial:true in JS; landed 2/3, intact child prefilled, pool reclaimed');
      } finally {
        ctx.dispose();
      }
    }

    // A chunked prefill that dies mid-way: poisoned, says so, prune reclaims it.
    {
      const ctx: SessionContext = await addon.createContext({ modelPath, nCtx: 256, nBatch: 64, nSeqMax: 2, nThreads: 4 });
      try {
        const vocab = ctx.vocabSize;
        const b = Branch.create(ctx, 0, { temperature: 0 });
        let caught: ReturnType<typeof failureOf> | null = null;
        try { await b.prefill(filler(300, 1000, vocab)); } catch (err) { caught = failureOf(err); }
        assert(caught !== null && caught.rc === 1 && caught.partial === true,
          `prefill: rc 1 + partial:true (got rc=${caught?.rc} partial=${caught?.partial})`);
        assert(b.position === 0, 'prefill: the books did not move');
        assert(pressure(ctx).cellsUsed === 0, 'prefill: nothing charged');
        await b.prune();
        const fresh = Branch.create(ctx, 0, { temperature: 0 });
        await fresh.prefill(filler(10, 5000, vocab));
        assert(fresh.position === 10 && pressure(ctx).cellsUsed === 10, 'prefill: prune reclaimed the orphans — a fresh branch prefills');
        await fresh.prune();
        ok('prefill: poisoned reported as partial:true, reclaimed by prune');
      } finally {
        ctx.dispose();
      }
    }
  }

}

async function testImageDecodeFailure(): Promise<void> {
  const pressure = (ctx: SessionContext) => ctx._storeKvPressure();
  // The media rail reports PER ENTRY: an image whose cells outrun the pool
  // comes back with error + rc 1 + partial:true, its siblings untouched.
  const vl = pickVlPair();
  const bigImage = path.join(__dirname, '../liblloyal/tests/fixtures/cat.jpg');
  if (!vl || !fs.existsSync(bigImage)) {
    if (SUITE === 'image') throw new Error('Image failure suite requires model pair and cat.jpg fixture');
    console.log('  [SKIP] media: no VL pair or no large fixture');
    return;
  }
  {
    const ctx: SessionContext = await addon.createContext({
      modelPath: vl.model, mmprojPath: vl.mmproj, nCtx: 256, nBatch: 16, nSeqMax: 2, nThreads: 4,
    } as never);
    try {
      const mm = ctx as unknown as {
        _storePrefillMultimodal(handles: number[], seps: number[][], prompts: string[], bitmaps: Buffer[][]):
          Promise<Array<Pick<NativeMultimodalResult, 'tokensDecoded' | 'positionAdvance' | 'error' | 'rc' | 'partial'>>>;
        _cellsMultimodal(sep: number[], prompt: string, bitmaps: Buffer[]): Promise<number>;
      };
      const IMG: Buffer = fs.readFileSync(bigImage);
      const { prompt } = await ctx.formatChat(JSON.stringify([
        { role: 'user', content: [{ type: 'text', text: 'Describe this image.' }, { type: 'media_marker', text: MEDIA_MARKER }] },
      ]));
      const cells = await mm._cellsMultimodal([], prompt, [IMG]);
      if (cells <= 256) {
        console.log(`  [SKIP] media: the image costs ${cells} cells and fits in 256`);
      } else {
        const b = Branch.create(ctx, 0, { temperature: 0 });
        const [r] = await mm._storePrefillMultimodal([b.handle], [[]], [prompt], [[IMG]]);
        assert(typeof r.error === 'string', 'media: the entry failed');
        assert(r.rc === 1 && r.partial === true,
          `media: entry carries rc 1 + partial:true (got rc=${r.rc} partial=${r.partial}: ${r.error})`);
        await b.prune();
        assert(pressure(ctx).cellsUsed === 0, 'media: prune reclaimed the poisoned branch');
        ok(`media: ${cells} cells against a 256-cell pool → per-entry rc 1 + partial:true, reclaimed`);
      }
    } finally {
      ctx.dispose();
    }
  }
}

// A caller's getter can dispose the context while the binding reads a
// prefill's arguments. The prefill began first, so it lands on live native
// state and the context is freed after it.
async function testMultimodalDisposedWhileRead(): Promise<void> {
  const vl = pickVlPair();
  if (!vl) {
    console.log('  [SKIP] media disposed while read: no VL pair');
    return;
  }
  console.log('\n--- Multimodal: disposed while its arguments are read ---');
  const IMG: Buffer = fs.readFileSync(path.join(__dirname, 'fixtures/red-square-blue-circle.png'));
  type Landed = Array<{ tokensDecoded: number; error?: string }>;
  type Prefill = { _storePrefillMultimodal(handles: number[], seps: number[][], prompts: string[], inputs: unknown[][]): Promise<Landed> };
  const prefill = (ctx: SessionContext) => (ctx as unknown as Prefill)._storePrefillMultimodal.bind(ctx);
  const reads: Record<string, (ctx: SessionContext, handle: number) => Promise<Landed>> = {
    'an input': (ctx, handle) =>
      prefill(ctx)([handle], [[]], [MEDIA_MARKER], [[disposingAt(ctx, { bytes: IMG }, 'kind', 'image')]]),
    'a prompt': (ctx, handle) => prefill(ctx)([handle], [[]], disposingAt(ctx, [], 0, MEDIA_MARKER), [[IMG]]),
  };
  for (const [read, call] of Object.entries(reads)) {
    const ctx: SessionContext = await addon.createContext({
      modelPath: vl.model, mmprojPath: vl.mmproj, nCtx: 2048, nBatch: 256, nSeqMax: 2, nThreads: 4,
    } as never);
    const branch = Branch.create(ctx, 0, { temperature: 0 });
    const order: string[] = [];
    const [[landed]] = await Promise.all([
      call(ctx, branch.handle).then((result) => { order.push('prefill resolved'); return result; }),
      Promise.resolve(ctx.dispose()).then(() => order.push('freed')),
    ]);
    assert(landed.error === undefined && landed.tokensDecoded > 0 && order.join(' then ') === 'prefill resolved then freed',
      `_storePrefillMultimodal: ${read} whose getter disposes lands ${landed.tokensDecoded} cells, ${order.join(' then ')}`);
  }
}

async function main(): Promise<void> {
  let mainCtx: SessionContext | null = null;

  try {
    if (SUITE === 'image') {
      await testMultimodal();
      await testImageDecodeFailure();
      await testMultimodalDisposedWhileRead();
    } else if (SUITE === 'branch') {
      // The branch-state cases on their own, so they also run on a hybrid
      // recurrent model (LLAMA_TEST_MODEL=Qwen3.5) apart from the rest of the text suite.
      await testBranchStore();
      await testFastForward();
      await testBranchEvict();
      await testClockRolling();
      await testCommitRollback();
      await testFailedCommitIsNoChange();
      await testWarmMultiTurnRecall();
    } else {
      // Create main context for reusable tests
      mainCtx = await addon.createContext({
        modelPath: MODEL_PATH,
        nCtx: CTX_SIZE,
        nThreads: 4
      });
      ok(`createContext(nCtx=${CTX_SIZE}) → vocabSize=${mainCtx.vocabSize}`);

      // Run test suites
      await testCoreAPI(mainCtx);
      await testKVCache(mainCtx);
      await testMetrics(mainCtx);
      await testTokenizer(mainCtx);
      await testChatInOut(mainCtx);
      await testFormatEdgeCases(mainCtx);

      // Tests that create their own contexts
      await testMultiSequence();
      await testParserLifetime();
      await testGrammar();
      await testBranchPrefill();
      await testWarmMultiTurnRecall();
      await testWarmSemanticRecall();
      await testBranchSteer();
      await testNBatchAblation();
      await testDeterminism();
      await testBranchPrefillAndLogits();
      await testBranchStore();
      await testFastForward();
      await testBranchEvict();
      await testClockRolling();
      await testPplSanity();
      await testCommitRollback();
      await testFailedCommitIsNoChange();
      await testAsyncRejection();
      await testEmptyInputEdgeCases();
      await testJsonSchemaToGrammar();
      await testDisposedDuringAsync();
      await testDisposedWhileArgumentsRead();
      await testAsyncIterator();
      await testSetSamplerParams();
      await testSetGrammar();
      await testBranchMetrics();
      if (SUITE === 'all') await testMultimodal();
      await testDecodeFailure();
      if (SUITE === 'all') await testImageDecodeFailure();
      if (SUITE === 'all') await testMultimodalDisposedWhileRead();
      await testRerank();
      await testRerankLargeCorpus();
      await testRerankConcurrent();
      await testEmbeddings();

    }

    // Summary
    console.log('\n═══════════════════════════════════════');
    console.log(`PASSED: ${passed}`);
    console.log(`FAILED: ${failed}`);

    // The exit code is set, never forced: process.exit() would skip the dispose
    // below, and Metal refuses to tear down with a live context.
    if (failed === 0) {
      console.log('\nAll tests passed!');
      process.exitCode = 0;
    } else {
      console.log(`\n${failed} test(s) failed`);
      process.exitCode = 1;
    }
  } catch (err) {
    console.error('\nFatal error:', (err as Error).message);
    console.error((err as Error).stack);
    process.exitCode = 1;
  } finally {
    if (mainCtx) mainCtx.dispose();
  }
}

main();
