#pragma once

#include <napi.h>
#include <lloyal/tokenizer.hpp>
#include <lloyal/metrics.hpp>
#include <lloyal/branch.hpp>
#include <lloyal/chat_in.hpp>
#include <llama/llama.h>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

// Forward declaration at GLOBAL scope — mtmd_context is llama.cpp/tools/mtmd's
// opaque C type. Declaring it here (not inside the namespace below) keeps the
// member/param types referring to ::mtmd_context, matching <mtmd.h>.
struct mtmd_context;

namespace liblloyal_node {

/**
 * Sampling parameters adapter for liblloyal compatibility
 *
 * liblloyal expects snake_case parameter names (top_k, penalty_repeat, etc.)
 * This struct satisfies liblloyal's SamplingParamsLike concept.
 */
struct LloyalSamplingParams {
  std::optional<float> temperature;
  std::optional<int32_t> top_k;
  std::optional<float> top_p;
  std::optional<float> typical_p;
  std::optional<float> min_p;
  std::optional<float> penalty_repeat;
  std::optional<float> penalty_freq;
  std::optional<float> penalty_present;
  std::optional<int32_t> penalty_last_n;
  std::optional<uint32_t> seed;

  // Equality operator for detecting param changes
  bool operator==(const LloyalSamplingParams& other) const {
    return temperature == other.temperature &&
           top_k == other.top_k &&
           top_p == other.top_p &&
           typical_p == other.typical_p &&
           min_p == other.min_p &&
           penalty_repeat == other.penalty_repeat &&
           penalty_freq == other.penalty_freq &&
           penalty_present == other.penalty_present &&
           penalty_last_n == other.penalty_last_n &&
           seed == other.seed;
  }

  bool operator!=(const LloyalSamplingParams& other) const {
    return !(*this == other);
  }
};

/**
 * Thin N-API wrapper over liblloyal
 *
 * Exposes raw llama.cpp inference primitives for testing and lightweight inference.
 * Design philosophy: Keep it thin, raw, and close to liblloyal APIs.
 *
 * Mirrors HybridSessionContext.cpp patterns but uses N-API instead of Nitro.
 */
class SessionContext : public Napi::ObjectWrap<SessionContext> {
public:
  static Napi::Object Init(Napi::Env env, Napi::Object exports);
  SessionContext(const Napi::CallbackInfo& info);
  ~SessionContext();

  /**
   * A call's hold on this context while the call runs, and while its work runs
   * on the native pool. Every call but dispose() holds one for its span (held),
   * and every worker a context queues owns one for its whole life: it keeps the
   * JS object from being collected, and the native state is freed only once
   * the last hold is released. Taken and released on the JS thread.
   */
  class InFlight {
  public:
    explicit InFlight(SessionContext& owner);
    ~InFlight();
    InFlight(const InFlight&) = delete;
    InFlight& operator=(const InFlight&) = delete;

  private:
    SessionContext& _owner;
    Napi::ObjectReference _self;
  };

  /**
   * `Method`, called under an InFlight hold. Reading a caller's object can run
   * a getter that calls dispose(); the call began first, so the free waits for
   * it and for any work it queues, as it waits for any other work in flight.
   * Init registers every method but dispose() through this.
   */
  template <Napi::Value (SessionContext::*Method)(const Napi::CallbackInfo&)>
  Napi::Value held(const Napi::CallbackInfo& info) {
    InFlight hold(*this);
    return (this->*Method)(info);
  }

  /**
   * Initialize context with model and llama_context
   * Called by CreateContext factory function after model loading completes
   * Pattern matches HybridSessionContext::initializeContext()
   */
  void initializeContext(
    std::shared_ptr<llama_model> model,
    llama_context* context,
    int32_t nBatch = lloyal::defaults::N_BATCH_INIT,
    bool embeddings = false
  );

  /**
   * Attach the mtmd (multimodal) context loaded from an mmproj file.
   * Called by CreateContext when options.mmprojPath is set. Ownership
   * transfers to this SessionContext (freed before the model, by freeNative()).
   */
  void initializeMultimodal(struct mtmd_context* mtmd);

private:
  // ===== CORE PRIMITIVES =====

  /**
   * Tokenize text to token IDs (async — dispatches to libuv thread pool)
   * Args: text (string)
   * Returns: Promise<number[]>
   */
  Napi::Value tokenize(const Napi::CallbackInfo& info);

  /**
   * Tokenize text to token IDs (sync — inline on main thread)
   * Args: text (string[, addSpecial: boolean])
   * Returns: number[]
   */
  Napi::Value tokenizeSync(const Napi::CallbackInfo& info);

  /**
   * Detokenize tokens to text
   * Args: tokens (number[])
   * Returns: Promise<string>
   */
  Napi::Value detokenize(const Napi::CallbackInfo& info);

  /**
   * Convert single token to text (sync, fast)
   * Args: token (number)
   * Returns: string
   */
  Napi::Value tokenToText(const Napi::CallbackInfo& info);
  Napi::Value tokenToBytes(const Napi::CallbackInfo& info);

  /**
   * Check if token is a stop token (EOS)
   * Args: token (number)
   * Returns: boolean
   */
  Napi::Value isStopToken(const Napi::CallbackInfo& info);

  /**
   * Get the model's end-of-generation token ID
   * Returns EOT token, falling back to EOS for Zephyr-style models
   */
  Napi::Value getEogToken(const Napi::CallbackInfo& info);

  /**
   * Get the model's turn separator token IDs
   * Returns tokens that close an assistant turn and transition to the next message
   */
  Napi::Value getTurnSeparator(const Napi::CallbackInfo& info);

  /**
   * Format messages using model's chat template (async — dispatches to libuv thread pool)
   * Args: messagesJson (string), templateOverride (optional string)
   * Returns: Promise<{ prompt: string, stopTokens: string[] }>
   */
  Napi::Value formatChat(const Napi::CallbackInfo& info);

  /**
   * Format messages using model's chat template (sync — inline on main thread)
   * Args: messagesJson (string), options? (object)
   * Returns: { prompt: string, stopTokens: string[], ... }
   */
  Napi::Value formatChatSync(const Napi::CallbackInfo& info);

  Napi::Value parseChatOutput(const Napi::CallbackInfo& info);

  /**
   * Get current KV cache position (number of tokens in cache)
   * Returns: number
   */
  Napi::Value kvCacheSize(const Napi::CallbackInfo& info);

  // ===== LIFECYCLE =====

  /**
   * Refuse every later call, and free the native state (projector, context,
   * model) once no call's work is still running on the native pool.
   * Returns: Promise<void>, resolved when the native state is freed; every
   * call returns the same Promise.
   */
  Napi::Value dispose(const Napi::CallbackInfo& info);

  // ===== PROPERTIES =====

  Napi::Value getVocabSize(const Napi::CallbackInfo& info);
  Napi::Value getMemorySize(const Napi::CallbackInfo& info);
  Napi::Value getNBatch(const Napi::CallbackInfo& info);

  // ===== KV CACHE MANAGEMENT =====

  Napi::Value kvCacheRemove(const Napi::CallbackInfo& info);
  Napi::Value kvCacheSave(const Napi::CallbackInfo& info);
  Napi::Value kvCacheLoad(const Napi::CallbackInfo& info);
  Napi::Value kvCacheClear(const Napi::CallbackInfo& info);

  /**
   * Atomic clear+reseed operation for KV cache compression
   * Args: sinks (Array<number>), tail (Array<number>)
   * Returns: void (Promise)
   */
  Napi::Value clearAndReseed(const Napi::CallbackInfo& info);

  // ===== KV SEQUENCE OPERATIONS =====

  /**
   * Copy KV cache from one sequence to another
   * Args: srcSeqId (number), dstSeqId (number), p0? (number), p1? (number)
   */
  Napi::Value kvSeqCopy(const Napi::CallbackInfo& info);

  /**
   * Keep only specified sequence, remove all others
   * Args: seqId (number)
   */
  Napi::Value kvSeqKeep(const Napi::CallbackInfo& info);

  /**
   * Get max position in sequence
   * Args: seqId (number)
   * Returns: number (-1 if empty)
   */
  Napi::Value kvSeqPosMax(const Napi::CallbackInfo& info);

  /**
   * Write KV cache state + tokens to a file for disk persistence
   * Args: sequenceId (number), filepath (string), tokens (number[])
   * Returns: Promise<number> (bytes written)
   */
  Napi::Value kvCacheWriteFile(const Napi::CallbackInfo& info);

  /**
   * Read KV cache state + tokens from a file
   * Args: sequenceId (number), filepath (string)
   * Returns: Promise<{ tokens: number[], bytesRead: number }>
   */
  Napi::Value kvCacheReadFile(const Napi::CallbackInfo& info);

  // ===== HELPERS =====

  Napi::Value jsonSchemaToGrammar(const Napi::CallbackInfo& info);
  Napi::Value jsonSchemaToGrammarSync(const Napi::CallbackInfo& info);
  Napi::Value validateChatTemplate(const Napi::CallbackInfo& info);

  // ===== EMBEDDING EXTRACTION =====

  /**
   * Encode tokens for embedding extraction
   * Unlike decode(), marks ALL tokens with logits=true
   * Args: tokens (number[])
   * Returns: Promise<void>
   */
  Napi::Value encode(const Napi::CallbackInfo& info);

  /**
   * Encode a multimodal input for embedding extraction: a prompt with media
   * markers and its typed media, read with the model's own special tokens
   * and placed whole by liblloyal's `embedding::encode`. Requires an
   * embedding context with an mmproj. Read the vector with getEmbeddings().
   * Args: (prompt: string,
   *        inputs: (Buffer | {kind: 'image'|'audio', bytes}
   *                 | {kind: 'video', frames, timestampsMs, timestampIntervalMs?, notes?})[],
   *        audioLimits?: {maxBytes, maxSamples})
   * Returns: Promise<void>; rejects when the input does not fit one dispatch,
   *   with nothing run.
   */
  Napi::Value encodeMultimodal(const Napi::CallbackInfo& info);

  /**
   * Get embeddings from context (after encode)
   * Args: normalize (optional boolean, default true for L2)
   * Returns: Float32Array
   */
  Napi::Value getEmbeddings(const Napi::CallbackInfo& info);

  /**
   * Get embedding dimension for model
   * Returns: number
   */
  Napi::Value getEmbeddingDimension(const Napi::CallbackInfo& info);

  /**
   * Check if context has pooling enabled
   * Returns: boolean
   */
  Napi::Value hasPooling(const Napi::CallbackInfo& info);

  // ===== BRANCH API (internal, wrapped by lib/Branch.ts) =====

  Napi::Value _branchCreate(const Napi::CallbackInfo& info);
  Napi::Value _branchFork(const Napi::CallbackInfo& info);
  Napi::Value _branchPrefill(const Napi::CallbackInfo& info);
  Napi::Value _branchSample(const Napi::CallbackInfo& info);
  Napi::Value _branchAccept(const Napi::CallbackInfo& info);
  Napi::Value _branchGetPosition(const Napi::CallbackInfo& info);
  Napi::Value _branchMaxPosition(const Napi::CallbackInfo& info);
  Napi::Value _branchGetPerplexity(const Napi::CallbackInfo& info);
  Napi::Value _branchGetLogits(const Napi::CallbackInfo& info);
  Napi::Value _branchLogitsAt(const Napi::CallbackInfo& info);
  Napi::Value _branchSetLogits(const Napi::CallbackInfo& info);
  Napi::Value _branchPrune(const Napi::CallbackInfo& info);
  Napi::Value _branchPruneSubtree(const Napi::CallbackInfo& info);
  Napi::Value _branchFastForward(const Napi::CallbackInfo& info);
  Napi::Value _branchEvict(const Napi::CallbackInfo& info);
  Napi::Value _branchRevision(const Napi::CallbackInfo& info);
  Napi::Value _branchLedger(const Napi::CallbackInfo& info);
  Napi::Value _branchParent(const Napi::CallbackInfo& info);
  Napi::Value _branchForkHead(const Napi::CallbackInfo& info);
  Napi::Value _branchChildren(const Napi::CallbackInfo& info);
  Napi::Value _branchIsLeaf(const Napi::CallbackInfo& info);
  Napi::Value _branchIsActive(const Napi::CallbackInfo& info);
  Napi::Value _branchSamplerChainReseed(const Napi::CallbackInfo& info);
  Napi::Value _branchSteer(const Napi::CallbackInfo& info);
  Napi::Value _branchClearSteer(const Napi::CallbackInfo& info);
  Napi::Value _branchSetSamplerParams(const Napi::CallbackInfo& info);
  Napi::Value _branchSetGrammar(const Napi::CallbackInfo& info);
  Napi::Value _branchSetGrammarLazy(const Napi::CallbackInfo& info);
  Napi::Value _branchSetGrammarOrder(const Napi::CallbackInfo& info);
  Napi::Value _branchModelEntropy(const Napi::CallbackInfo& info);
  Napi::Value _branchModelSurprisal(const Napi::CallbackInfo& info);
  Napi::Value _branchGetSamplingPerplexity(const Napi::CallbackInfo& info);
  Napi::Value _branchSetLogitBias(const Napi::CallbackInfo& info);
  Napi::Value _branchClearLogitBias(const Napi::CallbackInfo& info);

  // ===== STORE API (internal, wrapped by lib/BranchStore.js) =====

  Napi::Value _storeCommit(const Napi::CallbackInfo& info);
  Napi::Value _storePrefill(const Napi::CallbackInfo& info);

  /**
   * Multimodal prefill: per-branch sep tokens + templated prompt (with
   * media markers) + typed media bytes. The walk itself is liblloyal's:
   * `MtmdSource` yields text and media segments in order (an image or an
   * audio window is media; a video expands into image and text chunks) and
   * `BranchStore::decode_segments` places them (token rail / embedding rail).
   * Args: (handles: number[], sepTokens: number[][], prompts: string[],
   *        inputs: (Buffer | {kind: 'image'|'audio', bytes}
   *                 | {kind: 'video', frames, timestampsMs, timestampIntervalMs?, notes?})[][],
   *        audioLimits?: {maxBytes, maxSamples}[])
   * Returns: Promise<{tokensDecoded, positionAdvance, media, error?, rc?, partial?}[]>;
   *   media is [{input, p0, p1}] where input indexes that branch's inputs and p0/p1 are the landed branch positions.
   *   — per-entry outcomes; a failed entry carries `error`, and when the
   *   failure came from llama_decode, its `rc` and `partial` (see DecodeError).
   */
  Napi::Value _storePrefillMultimodal(const Napi::CallbackInfo& info);
  Napi::Value _cellsMultimodal(const Napi::CallbackInfo& info);

  /** True when the loaded mmproj has a vision encoder (no mmproj → false). */
  Napi::Value supportsVision(const Napi::CallbackInfo& info);
  /** True when the loaded mmproj has an audio encoder (no mmproj → false). */
  Napi::Value supportsAudio(const Napi::CallbackInfo& info);
  /** Audio encoder sample rate, or zero when no audio encoder is loaded. */
  Napi::Value audioSampleRate(const Napi::CallbackInfo& info);
  Napi::Value _storeMergeLogits(const Napi::CallbackInfo& info);
  Napi::Value _storeRetainOnly(const Napi::CallbackInfo& info);
  Napi::Value _storeAvailable(const Napi::CallbackInfo& info);
  Napi::Value _storeKvPressure(const Napi::CallbackInfo& info);

  // ===== SCORING API =====

  Napi::Value _scoreGroup(const Napi::CallbackInfo& info);

private:
  // ===== INTERNAL STATE =====

  std::shared_ptr<llama_model> _model;
  llama_context* _context = nullptr;
  /// mtmd multimodal context (owned; nullptr when no mmproj was loaded).
  /// Freed BEFORE _model in freeNative() — mtmd holds a reference to the model.
  struct mtmd_context* _mtmdContext = nullptr;
  /// Set by dispose(): every later call is refused, and the native state is
  /// freed once `_inFlight` reaches zero.
  bool _disposed = false;
  /// Holds taken by calls still running and by workers whose native work has
  /// not completed (InFlight).
  size_t _inFlight = 0;
  /// What dispose() returns, resolved by freeNative().
  std::optional<Napi::Promise::Deferred> _freed;
  Napi::Reference<Napi::Promise> _freedPromise;

  /// Drain the branch store, then free the projector, the context and the
  /// model, in that order. Idempotent; resolves dispose()'s Promise if any.
  void freeNative();
  int32_t _nBatch = lloyal::defaults::N_BATCH_INIT;
  /// Created with embeddings on: a multimodal input is then read with the
  /// model's own special tokens, whether it is measured or encoded.
  bool _embeddings = false;

  // ===== BRANCH STORE =====
  lloyal::branch::BranchStore _branchStore{16};  // capacity 16

  // ===== TURN SEPARATOR CACHE =====
  std::vector<llama_token> _turnSeparatorCache;
  bool _turnSeparatorCached = false;

  // ===== INLINE HELPERS =====
  // Pattern matches HybridSessionContext.hpp:170-176

  inline void ensureNotDisposed() {
    if (_disposed) {
      throw Napi::Error::New(Env(), "Context has been disposed");
    }
  }

  // Parse base string ("nats", "bits", "base10") to lloyal::metrics::Base enum
  static lloyal::metrics::Base parseBase(const std::string& baseStr);
};

/**
 * Factory function: createContext(options)
 *
 * Args: { modelPath: string, nCtx?: number, nThreads?: number }
 * Returns: SessionContext
 */
Napi::Value CreateContext(const Napi::CallbackInfo& info);

} // namespace liblloyal_node
