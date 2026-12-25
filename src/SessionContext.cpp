#include "SessionContext.hpp"
#include "Addon.hpp"
#include "ChatParser.hpp"
#include "BackendManager.hpp"
#include "FileSystem.h"
#include <lloyal/sampler.hpp>
#include <lloyal/tokenizer.hpp>
#include <lloyal/common.hpp>
#include <lloyal/model_registry.hpp>
#include <lloyal/chat_in.hpp>
#include <lloyal/chat_out.hpp>
#include <lloyal/grammar.hpp>
#include <lloyal/kv.hpp>
#include <lloyal/logits.hpp>
#include <lloyal/embedding.hpp>
#include <lloyal/metrics.hpp>
#include <mtmd.h>
#include <lloyal/mtmd.hpp>
#include <algorithm>
#include <limits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>

namespace liblloyal_node {

/** One JS-number boundary rule: finite, integral, and inside [minimum, maximum]. */
template <typename T>
static T parseIntegerValue(const Napi::Value& value, double minimum, double maximum,
                           const std::string& message) {
  Napi::Env env = value.Env();
  if (!value.IsNumber()) {
    throw Napi::TypeError::New(env, message);
  }
  const double number = value.As<Napi::Number>().DoubleValue();
  if (!std::isfinite(number) || std::trunc(number) != number ||
      number < minimum || number > maximum) {
    throw Napi::RangeError::New(env, message);
  }
  return static_cast<T>(number);
}

static llama_pos parsePosition(const Napi::Value& value, const char* who) {
  return parseIntegerValue<llama_pos>(value,
      static_cast<double>(std::numeric_limits<llama_pos>::min()),
      static_cast<double>(std::numeric_limits<llama_pos>::max()),
      std::string(who) + ": positions must be finite 32-bit integers");
}

static llama_seq_id parseSeqId(const Napi::Value& value, const char* who) {
  return parseIntegerValue<llama_seq_id>(value,
      static_cast<double>(std::numeric_limits<llama_seq_id>::min()),
      static_cast<double>(std::numeric_limits<llama_seq_id>::max()),
      std::string(who) + ": sequence id must be a finite 32-bit integer");
}

static lloyal::branch::BranchHandle parseBranchHandle(const Napi::Value& value, const char* who) {
  return parseIntegerValue<lloyal::branch::BranchHandle>(value, 0,
      static_cast<double>(std::numeric_limits<uint32_t>::max()),
      std::string(who) + ": handle must be a 32-bit unsigned integer");
}

// ===== ADAPTER FOR LIBLLOYAL COMPATIBILITY =====
//
// LloyalSamplingParams is now defined in SessionContext.hpp
// This function converts JS object params to that structure.

// Convert JS object params → liblloyal-compatible structure
// Currently supports basic parameters (temperature, topK, topP, minP, seed)
// and penalty group (repeat, frequency, presence, lastN).
// Advanced parameters (mirostat, dry, xtc, typical_p) to be added as liblloyal adds support.
static LloyalSamplingParams adaptSamplingParamsFromJS(Napi::Object paramsObj) {
  LloyalSamplingParams adapted;

  // Direct mappings (camelCase → snake_case)
  if (paramsObj.Has("temperature") && paramsObj.Get("temperature").IsNumber()) {
    adapted.temperature = paramsObj.Get("temperature").As<Napi::Number>().FloatValue();
  }
  if (paramsObj.Has("topK") && paramsObj.Get("topK").IsNumber()) {
    adapted.top_k = paramsObj.Get("topK").As<Napi::Number>().Int32Value();
  }
  if (paramsObj.Has("topP") && paramsObj.Get("topP").IsNumber()) {
    adapted.top_p = paramsObj.Get("topP").As<Napi::Number>().FloatValue();
  }
  if (paramsObj.Has("minP") && paramsObj.Get("minP").IsNumber()) {
    adapted.min_p = paramsObj.Get("minP").As<Napi::Number>().FloatValue();
  }
  if (paramsObj.Has("seed") && paramsObj.Get("seed").IsNumber()) {
    adapted.seed = static_cast<uint32_t>(paramsObj.Get("seed").As<Napi::Number>().Int64Value());
  }

  // Extract from penalties group
  if (paramsObj.Has("penalties") && paramsObj.Get("penalties").IsObject()) {
    Napi::Object penalties = paramsObj.Get("penalties").As<Napi::Object>();

    if (penalties.Has("repeat") && penalties.Get("repeat").IsNumber()) {
      adapted.penalty_repeat = penalties.Get("repeat").As<Napi::Number>().FloatValue();
    }
    if (penalties.Has("frequency") && penalties.Get("frequency").IsNumber()) {
      adapted.penalty_freq = penalties.Get("frequency").As<Napi::Number>().FloatValue();
    }
    if (penalties.Has("presence") && penalties.Get("presence").IsNumber()) {
      adapted.penalty_present = penalties.Get("presence").As<Napi::Number>().FloatValue();
    }
    if (penalties.Has("lastN") && penalties.Get("lastN").IsNumber()) {
      adapted.penalty_last_n = penalties.Get("lastN").As<Napi::Number>().Int32Value();
    }
  }

  // Future: Extract from advanced group when liblloyal adds support
  // - typical_p (Locally Typical Sampling)
  // - mirostat (Mirostat 1.0/2.0)
  // - dry (Don't Repeat Yourself)
  // - xtc (Extended Temperature Scaling)

  return adapted;
}

// ===== ASYNC WORKER CLASSES =====

/**
 * Every worker a context queues holds that context until its work completes,
 * so dispose() and the collector never free native state a pool thread is
 * still using (see SessionContext::InFlight).
 */
class ContextWorker : public Napi::AsyncWorker {
protected:
  ContextWorker(Napi::Env env, SessionContext& owner) : AsyncWorker(env), _inFlight(owner) {}

private:
  SessionContext::InFlight _inFlight;
};

/**
 * AsyncWorker for kvCacheRemove operation
 * Pattern matches HybridSessionContext.cpp:550-571
 */
class KVCacheRemoveWorker : public ContextWorker {
public:
  KVCacheRemoveWorker(Napi::Env env, SessionContext& owner, llama_context* ctx, double sequenceId, double start, double end)
    : ContextWorker(env, owner), _deferred(env), _ctx(ctx),
      _sequenceId(static_cast<llama_seq_id>(sequenceId)),
      _start(static_cast<llama_pos>(start)),
      _end(static_cast<llama_pos>(end)) {}

  void Execute() override {
    bool success = lloyal::kv::remove_range(_ctx, _sequenceId, _start, _end);
    if (!success) {
      SetError("Failed to remove KV range - see logs for details");
    }
  }

  void OnOK() override {
    _deferred.Resolve(Env().Undefined());
  }

  void OnError(const Napi::Error& err) override {
    _deferred.Reject(err.Value());
  }

  Napi::Promise GetPromise() { return _deferred.Promise(); }

private:
  Napi::Promise::Deferred _deferred;
  llama_context* _ctx;
  llama_seq_id _sequenceId;
  llama_pos _start;
  llama_pos _end;
};

/**
 * AsyncWorker for kvCacheSave operation
 * Pattern matches HybridSessionContext.cpp:585-614
 */
class KVCacheSaveWorker : public ContextWorker {
public:
  KVCacheSaveWorker(Napi::Env env, SessionContext& owner, llama_context* ctx, double sequenceId)
    : ContextWorker(env, owner), _deferred(env), _ctx(ctx),
      _sequenceId(static_cast<llama_seq_id>(sequenceId)) {}

  void Execute() override {
    // Get size needed for state buffer
    size_t size = lloyal::kv::state_size(_ctx, _sequenceId);
    if (size == 0) {
      SetError("Failed to get state size - both per-sequence and global queries failed");
      return;
    }

    // Allocate buffer
    _stateData.resize(size);

    // Save state to buffer
    size_t written = lloyal::kv::state_save(_ctx, _sequenceId, _stateData.data(), size);
    if (written == 0) {
      SetError("Failed to save state - both per-sequence and global save failed");
      return;
    }

    // Truncate to actual written size if needed
    if (written < size) {
      _stateData.resize(written);
    }
  }

  void OnOK() override {
    Napi::Env env = Env();
    // Create Buffer (Node.js version of ArrayBuffer)
    Napi::Buffer<uint8_t> buffer = Napi::Buffer<uint8_t>::Copy(env, _stateData.data(), _stateData.size());
    _deferred.Resolve(buffer);
  }

  void OnError(const Napi::Error& err) override {
    _deferred.Reject(err.Value());
  }

  Napi::Promise GetPromise() { return _deferred.Promise(); }

private:
  Napi::Promise::Deferred _deferred;
  llama_context* _ctx;
  llama_seq_id _sequenceId;
  std::vector<uint8_t> _stateData;
};

/**
 * AsyncWorker for kvCacheLoad operation
 * Pattern matches HybridSessionContext.cpp:616-642
 */
class KVCacheLoadWorker : public ContextWorker {
public:
  KVCacheLoadWorker(Napi::Env env, SessionContext& owner, llama_context* ctx, double sequenceId,
                    const uint8_t* stateData, size_t stateSize)
    : ContextWorker(env, owner), _deferred(env), _ctx(ctx),
      _sequenceId(static_cast<llama_seq_id>(sequenceId)),
      _stateData(stateData, stateData + stateSize) {}

  void Execute() override {
    if (_stateData.empty()) {
      SetError("Invalid state buffer - cannot restore");
      return;
    }

    // Restore state from buffer
    size_t read = lloyal::kv::state_load(_ctx, _sequenceId, _stateData.data(), _stateData.size());
    if (read == 0) {
      SetError("Failed to load state - both per-sequence and global restore failed");
    }
  }

  void OnOK() override {
    _deferred.Resolve(Env().Undefined());
  }

  void OnError(const Napi::Error& err) override {
    _deferred.Reject(err.Value());
  }

  Napi::Promise GetPromise() { return _deferred.Promise(); }

private:
  Napi::Promise::Deferred _deferred;
  llama_context* _ctx;
  llama_seq_id _sequenceId;
  std::vector<uint8_t> _stateData;
};

/**
 * AsyncWorker for kvCacheClear operation
 * Pattern matches HybridSessionContext.cpp:279-290
 */
class KVCacheClearWorker : public ContextWorker {
public:
  KVCacheClearWorker(Napi::Env env, SessionContext& owner, llama_context* ctx)
    : ContextWorker(env, owner), _deferred(env), _ctx(ctx) {}

  void Execute() override {
    // Use convenience overload
    lloyal::kv::clear_all(_ctx);
  }

  void OnOK() override {
    _deferred.Resolve(Env().Undefined());
  }

  void OnError(const Napi::Error& err) override {
    _deferred.Reject(err.Value());
  }

  Napi::Promise GetPromise() { return _deferred.Promise(); }

private:
  Napi::Promise::Deferred _deferred;
  llama_context* _ctx;
};

/**
 * AsyncWorker for clearAndReseed operation (StreamingLLM)
 * Uses lloyal::kv::clear_and_reseed() - the validated API
 */
class ClearAndReseedWorker : public ContextWorker {
public:
  ClearAndReseedWorker(Napi::Env env, SessionContext& owner, llama_context* ctx,
                       std::vector<llama_token> sinks,
                       std::vector<llama_token> tail,
                       int32_t n_batch)
    : ContextWorker(env, owner), _deferred(env), _ctx(ctx),
      _sinks(std::move(sinks)), _tail(std::move(tail)), _n_batch(n_batch) {}

  void Execute() override {
    // Use lloyal::kv::clear_and_reseed() - handles clear+decode atomically
    lloyal::kv::clear_and_reseed(_ctx, _sinks, _tail, _n_batch);
  }

  void OnOK() override {
    _deferred.Resolve(Env().Undefined());
  }

  void OnError(const Napi::Error& err) override {
    _deferred.Reject(err.Value());
  }

  Napi::Promise GetPromise() { return _deferred.Promise(); }

private:
  Napi::Promise::Deferred _deferred;
  llama_context* _ctx;
  std::vector<llama_token> _sinks;
  std::vector<llama_token> _tail;
  int32_t _n_batch;
};

/**
 * AsyncWorker for kvCacheWriteFile operation
 * Writes KV cache state + tokens to a file for disk persistence
 */
class KVCacheWriteFileWorker : public ContextWorker {
public:
  KVCacheWriteFileWorker(Napi::Env env, SessionContext& owner, llama_context* ctx, llama_seq_id seq,
                         const std::string& filepath, std::vector<llama_token> tokens)
    : ContextWorker(env, owner), _deferred(env), _ctx(ctx), _seq(seq),
      _filepath(filepath), _tokens(std::move(tokens)) {}

  void Execute() override {
    _bytesWritten = lloyal::kv::write_file(_ctx, _seq, _filepath, _tokens);
    if (_bytesWritten == 0) {
      SetError("Failed to write KV cache to file");
    }
  }

  void OnOK() override {
    _deferred.Resolve(Napi::Number::New(Env(), static_cast<double>(_bytesWritten)));
  }

  void OnError(const Napi::Error& err) override {
    _deferred.Reject(err.Value());
  }

  Napi::Promise GetPromise() { return _deferred.Promise(); }

private:
  Napi::Promise::Deferred _deferred;
  llama_context* _ctx;
  llama_seq_id _seq;
  std::string _filepath;
  std::vector<llama_token> _tokens;
  size_t _bytesWritten = 0;
};

/**
 * AsyncWorker for kvCacheReadFile operation
 * Reads KV cache state + tokens from a file
 */
class KVCacheReadFileWorker : public ContextWorker {
public:
  KVCacheReadFileWorker(Napi::Env env, SessionContext& owner, llama_context* ctx, llama_seq_id seq,
                        const std::string& filepath)
    : ContextWorker(env, owner), _deferred(env), _ctx(ctx), _seq(seq), _filepath(filepath) {}

  void Execute() override {
    try {
      _result = lloyal::kv::read_file(_ctx, _seq, _filepath);
    } catch (const std::exception& e) {
      SetError(e.what());
    }
  }

  void OnOK() override {
    Napi::Env env = Env();
    Napi::Object result = Napi::Object::New(env);

    // Convert tokens to JS array
    Napi::Array jsTokens = Napi::Array::New(env, _result.tokens.size());
    for (size_t i = 0; i < _result.tokens.size(); i++) {
      jsTokens[i] = Napi::Number::New(env, static_cast<double>(_result.tokens[i]));
    }

    result.Set("tokens", jsTokens);
    result.Set("bytesRead", Napi::Number::New(env, static_cast<double>(_result.bytes_read)));

    _deferred.Resolve(result);
  }

  void OnError(const Napi::Error& err) override {
    _deferred.Reject(err.Value());
  }

  Napi::Promise GetPromise() { return _deferred.Promise(); }

private:
  Napi::Promise::Deferred _deferred;
  llama_context* _ctx;
  llama_seq_id _seq;
  std::string _filepath;
  lloyal::kv::FileData _result;
};

/**
 * AsyncWorker for tokenize operation
 */
class TokenizeWorker : public ContextWorker {
public:
  TokenizeWorker(Napi::Env env, SessionContext& owner, std::shared_ptr<llama_model> model,
                 const std::string& text, bool addSpecial, bool addSpecialOverridden)
    : ContextWorker(env, owner), _deferred(env), _model(model), _text(text),
      _addSpecial(addSpecial), _addSpecialOverridden(addSpecialOverridden) {}

  void Execute() override {
    if (_addSpecialOverridden) {
      const llama_vocab* vocab = llama_model_get_vocab(_model.get());
      _result = lloyal::tokenizer::tokenize(vocab, _text, _addSpecial, true);
    } else {
      // Use convenience overload that auto-extracts vocab and handles add_bos
      _result = lloyal::tokenizer::tokenize(_model.get(), _text);
    }
    if (_result.empty()) {
      SetError("Tokenization failed");
    }
  }

  void OnOK() override {
    Napi::Env env = Env();
    Napi::Array jsTokens = Napi::Array::New(env, _result.size());
    for (size_t i = 0; i < _result.size(); i++) {
      jsTokens[i] = Napi::Number::New(env, static_cast<double>(_result[i]));
    }
    _deferred.Resolve(jsTokens);
  }

  void OnError(const Napi::Error& err) override {
    _deferred.Reject(err.Value());
  }

  Napi::Promise GetPromise() { return _deferred.Promise(); }

private:
  Napi::Promise::Deferred _deferred;
  std::shared_ptr<llama_model> _model;
  std::string _text;
  bool _addSpecial;
  bool _addSpecialOverridden;
  std::vector<llama_token> _result;
};

/**
 * AsyncWorker for decode operation
 */
/**
 * AsyncWorker for encode operation (embedding extraction)
 * Unlike DecodeWorker, marks ALL tokens with logits=true
 */
class EncodeWorker : public ContextWorker {
public:
  EncodeWorker(Napi::Env env, SessionContext& owner, llama_context* ctx, const std::vector<llama_token>& tokens, int32_t nBatch)
    : ContextWorker(env, owner), _deferred(env), _ctx(ctx), _tokens(tokens), _nBatch(nBatch) {}

  void Execute() override {
    try {
      lloyal::embedding::encode(_ctx, _tokens, _nBatch);
    } catch (const std::exception& e) {
      SetError(e.what());
    }
  }

  void OnOK() override {
    _deferred.Resolve(Env().Undefined());
  }

  void OnError(const Napi::Error& err) override {
    _deferred.Reject(err.Value());
  }

  Napi::Promise GetPromise() { return _deferred.Promise(); }

private:
  Napi::Promise::Deferred _deferred;
  llama_context* _ctx;
  std::vector<llama_token> _tokens;
  int32_t _nBatch;
};

/**
 * AsyncWorker for detokenize operation
 */
class DetokenizeWorker : public ContextWorker {
public:
  DetokenizeWorker(Napi::Env env, SessionContext& owner, std::shared_ptr<llama_model> model, const std::vector<llama_token>& tokens)
    : ContextWorker(env, owner), _deferred(env), _model(model), _tokens(tokens) {}

  void Execute() override {
    // Use convenience overload that auto-extracts vocab
    _result = lloyal::tokenizer::detokenize_batch(_model.get(), _tokens);
  }

  void OnOK() override {
    _deferred.Resolve(Napi::String::New(Env(), _result));
  }

  void OnError(const Napi::Error& err) override {
    _deferred.Reject(err.Value());
  }

  Napi::Promise GetPromise() { return _deferred.Promise(); }

private:
  Napi::Promise::Deferred _deferred;
  std::shared_ptr<llama_model> _model;
  std::vector<llama_token> _tokens;
  std::string _result;
};

// Forward declaration — defined after parseFormatChatArgs
static Napi::Object marshalFormatResult(Napi::Env env, lloyal::chat_in::FormatResult&& r);

/**
 * AsyncWorker for formatChat operation
 */
class FormatChatWorker : public ContextWorker {
public:
  FormatChatWorker(Napi::Env env, SessionContext& owner, std::shared_ptr<llama_model> model,
                   const lloyal::chat_in::FormatInputs& inputs)
    : ContextWorker(env, owner), _deferred(env), _model(model), _inputs(inputs) {}

  void Execute() override {
    try {
      lloyal::chat_in::FormatResult result = lloyal::chat_in::format(
        _model.get(), _inputs
      );

      if (result.prompt.empty()) {
        SetError("Chat template formatting failed");
        return;
      }

      _result = result;
    } catch (const std::exception& e) {
      SetError(e.what());
    }
  }

  // The result is marshalled on the main thread, where its parser handle is made.
  void OnOK() override {
    _deferred.Resolve(marshalFormatResult(Env(), std::move(_result)));
  }

  void OnError(const Napi::Error& err) override {
    _deferred.Reject(err.Value());
  }

  Napi::Promise GetPromise() { return _deferred.Promise(); }

private:
  Napi::Promise::Deferred _deferred;
  std::shared_ptr<llama_model> _model;
  lloyal::chat_in::FormatInputs _inputs;
  lloyal::chat_in::FormatResult _result;
};

// ===== BRANCH / STORE / DECODE ASYNC WORKERS =====

/**
 * AsyncWorker for bulk branch decode + logits capture (prompt injection)
 * Wraps lloyal::branch::prefill on libuv pool thread
 */
class BranchPrefillWorker : public ContextWorker {
public:
  BranchPrefillWorker(Napi::Env env, SessionContext& owner,
                      lloyal::branch::BranchStore& store,
                      lloyal::branch::BranchHandle handle,
                      std::vector<llama_token> tokens)
    : ContextWorker(env, owner), _deferred(env), _store(store), _handle(handle),
      _tokens(std::move(tokens)) {}

  void Execute() override {
    try {
      lloyal::branch::prefill(_handle, _tokens.data(), _tokens.size(), _store);
    } catch (const std::exception& e) { SetError(e.what()); }
  }

  void OnOK() override { _deferred.Resolve(Env().Undefined()); }
  void OnError(const Napi::Error& err) override { _deferred.Reject(err.Value()); }
  Napi::Promise GetPromise() { return _deferred.Promise(); }

private:
  Napi::Promise::Deferred _deferred;
  lloyal::branch::BranchStore& _store;
  lloyal::branch::BranchHandle _handle;
  std::vector<llama_token> _tokens;
};

/**
 * AsyncWorker for batched multi-branch commit (accept + decode_each)
 * Accept-first ordering with rollback: accepts tokens for correct PPL measurement,
 * then decodes. On decode failure, restores sampler/grammar/metrics from clones,
 * and the revision of every branch the failure left intact, so a failed commit
 * is no change to fast_forward. A poisoned branch keeps the bump poisoning gave it.
 */
class StoreCommitWorker : public ContextWorker {
public:
  StoreCommitWorker(Napi::Env env, SessionContext& owner,
                    lloyal::branch::BranchStore& store,
                    std::vector<lloyal::branch::DecodeEachItem> items)
    : ContextWorker(env, owner), _deferred(env), _store(store), _items(std::move(items)) {}

  void Execute() override {
    // RAII snapshot of accept-mutable state. Destructor frees anything still
    // owned, so partial clones from a throwing OOM don't leak.
    struct Snapshot {
      lloyal::branch::SamplerChainHandle sampler = 0;
      lloyal::branch::GrammarHandle grammar = 0;
      lloyal::branch::MetricsHandle metrics = 0;
      uint64_t revision = 0;
      lloyal::branch::BranchStore* store = nullptr;

      ~Snapshot() {
        if (!store) return;
        if (sampler) store->free_sampler(sampler);
        if (grammar) store->free_grammar(grammar);
        if (metrics) store->free_metrics(metrics);
      }

      void restore_into(lloyal::branch::BranchState& st) {
        std::swap(sampler, st.sampler_chain);
        std::swap(grammar, st.grammar);
        std::swap(metrics, st.metrics);
        if (!st.poisoned) st.revision = revision;
      }
    };

    // Pre-size with unique_ptr so the vector never needs to move elements
    std::vector<std::unique_ptr<Snapshot>> snaps(_items.size());

    try {
      // Phase 0: one entry per branch, refused before anything is accepted
      std::vector<lloyal::branch::BranchHandle> handles;
      handles.reserve(_items.size());
      for (const auto& item : _items) handles.push_back(item.handle);
      lloyal::branch::require_distinct_handles(handles, "StoreCommitWorker");

      // Phase 1: snapshot all accept-mutable state (no mutations yet)
      for (size_t i = 0; i < _items.size(); ++i) {
        auto* st = _store.get(_items[i].handle);
        if (!st) throw std::runtime_error("StoreCommitWorker: invalid handle");

        auto s = std::make_unique<Snapshot>();
        s->store = &_store;
        s->sampler = st->sampler_chain != 0
            ? _store.clone_sampler(st->sampler_chain) : 0;
        s->grammar = st->grammar != 0
            ? _store.clone_grammar(st->grammar) : 0;
        s->metrics = st->metrics != 0
            ? _store.clone_metrics(st->metrics) : 0;
        s->revision = st->revision;
        snaps[i] = std::move(s);
      }

      // Phase 2: accept all tokens (in-memory state mutation, won't throw)
      for (auto& item : _items)
        lloyal::branch::accept_token(item.handle, item.token, _store);

      // Phase 3: decode (single GPU batch — the only realistic failure point)
      _store.decode_each(_items);

      // Success — discard snapshots
      snaps.clear();

    } catch (const std::exception& e) {
      // Restore all branches — un-mutated branches get a harmless equivalent swap
      for (size_t i = 0; i < _items.size(); ++i) {
        auto* st = _store.get(_items[i].handle);
        if (st && snaps[i]) snaps[i]->restore_into(*st);
      }
      // ~Snapshot frees the swapped-out (post-accept) state

      // One arm, dynamic_cast for the rc — no catch-order hazard. The typed
      // exception never crosses N-API; the rc travels as data (see OnError).
      if (const auto* de = dynamic_cast<const lloyal::decode::DecodeError*>(&e)) { _rc = de->rc; _partial = de->partial; }
      SetError(e.what());
    }
  }

  void OnOK() override { _deferred.Resolve(Env().Undefined()); }
  void OnError(const Napi::Error& err) override {
    // Attach the rc to the JS error we construct — a property on an object we
    // own, set on the JS thread. This is the whole boundary crossing.
    if (_rc != 0) {
      auto o = err.Value().As<Napi::Object>();
      o.Set("rc", Napi::Number::New(Env(), _rc));
      o.Set("partial", Napi::Boolean::New(Env(), _partial));
    }
    _deferred.Reject(err.Value());
  }
  Napi::Promise GetPromise() { return _deferred.Promise(); }

private:
  Napi::Promise::Deferred _deferred;
  int32_t _rc = 0;
  bool _partial = false;
  lloyal::branch::BranchStore& _store;
  std::vector<lloyal::branch::DecodeEachItem> _items;
};

/**
 * AsyncWorker for multi-branch prefill (decode_scatter)
 * Owns token storage; rebuilds spans in Execute() from owned vectors
 */
class StorePrefillWorker : public ContextWorker {
public:
  StorePrefillWorker(Napi::Env env, SessionContext& owner,
                     lloyal::branch::BranchStore& store,
                     std::vector<lloyal::branch::BranchHandle> handles,
                     std::vector<std::vector<llama_token>> tokenStorage)
    : ContextWorker(env, owner), _deferred(env), _store(store),
      _handles(std::move(handles)), _tokenStorage(std::move(tokenStorage)) {}

  void Execute() override {
    try {
      // Rebuild DecodeScatterItems with spans into owned storage
      std::vector<lloyal::branch::DecodeScatterItem> items(_handles.size());
      for (size_t i = 0; i < _handles.size(); i++) {
        items[i].handle = _handles[i];
        items[i].tokens = _tokenStorage[i];
      }
      _store.decode_scatter(items);
    } catch (const std::exception& e) {
      // One arm, dynamic_cast for the rc — no catch-order hazard.
      if (const auto* de = dynamic_cast<const lloyal::decode::DecodeError*>(&e)) { _rc = de->rc; _partial = de->partial; }
      SetError(e.what());
    }
  }

  void OnOK() override { _deferred.Resolve(Env().Undefined()); }
  void OnError(const Napi::Error& err) override {
    if (_rc != 0) {
      auto o = err.Value().As<Napi::Object>();
      o.Set("rc", Napi::Number::New(Env(), _rc));
      o.Set("partial", Napi::Boolean::New(Env(), _partial));
    }
    _deferred.Reject(err.Value());
  }
  Napi::Promise GetPromise() { return _deferred.Promise(); }

private:
  Napi::Promise::Deferred _deferred;
  int32_t _rc = 0;
  bool _partial = false;
  lloyal::branch::BranchStore& _store;
  std::vector<lloyal::branch::BranchHandle> _handles;
  std::vector<std::vector<llama_token>> _tokenStorage;
};

struct OwnedMedia {
  /** A video's frames, times and notes, owned off-thread; `frameViews` and `noteViews` borrow from them. */
  struct Video {
    std::vector<std::vector<uint8_t>> frames;
    std::vector<int64_t> timestampsMs;
    int64_t timestampIntervalMs = 5000;
    std::vector<std::pair<int64_t, std::string>> notes;
    std::vector<std::span<const uint8_t>> frameViews;
    std::vector<lloyal::VideoNote> noteViews;

    void borrow() {
      frameViews.assign(frames.begin(), frames.end());
      noteViews.clear();
      for (const auto& [atMs, text] : notes) noteViews.push_back({atMs, text});
    }
    lloyal::VideoFrames view() const {
      return {frameViews, timestampsMs, timestampIntervalMs, noteViews};
    }
  };
  struct Input {
    lloyal::MediaInput::Kind kind;
    std::vector<uint8_t> bytes;
    Video video;
  };
  std::vector<Input> inputs;
  lloyal::AudioLimits limits;
  std::string error;

  std::vector<lloyal::MediaInput> views() const {
    std::vector<lloyal::MediaInput> result;
    result.reserve(inputs.size());
    for (const auto& input : inputs) result.push_back({input.kind, input.bytes, input.video.view()});
    return result;
  }
};

static size_t audioLimit(Napi::Object limits, const char* name) {
  const double maximum = std::min(9007199254740991.0,
      static_cast<double>(std::numeric_limits<size_t>::max()));
  return parseIntegerValue<size_t>(limits.Get(name), 1, maximum,
      std::string("audio limit ") + name + " must be a positive safe integer");
}

static std::span<const uint8_t> mediaBytes(Napi::Value value) {
  const bool isU8 = value.IsTypedArray() &&
      value.As<Napi::TypedArray>().TypedArrayType() == napi_uint8_array;
  if (!isU8) {
    throw Napi::TypeError::New(value.Env(), "media bytes must be Buffer/Uint8Array");
  }
  auto bytes = value.As<Napi::Uint8Array>();
  return {bytes.Data(), bytes.ElementLength()};
}

static int64_t videoMs(Napi::Value value, const char* what) {
  return parseIntegerValue<int64_t>(value, 0, 9007199254740991.0,
      std::string(what) + " must be a non-negative safe integer");
}

static Napi::Array videoList(Napi::Object input, const char* name, bool required) {
  const auto value = input.Get(name);
  if (!required && value.IsUndefined()) return Napi::Array::New(input.Env());
  if (!value.IsArray()) throw Napi::TypeError::New(input.Env(), std::string("video ") + name + " must be an array");
  return value.As<Napi::Array>();
}

static const char* const kMediaKinds = "media kind must be image, audio or video";

// Borrow JS views only during marshalling. Check the aggregate byte budget
// before allocating worker copies; native admission still validates the WAV
// and decoded sample budget before the audio decoder can allocate samples.
static OwnedMedia copyMedia(Napi::Array values, Napi::Value budget) {
  OwnedMedia result;
  if (!budget.IsUndefined()) {
    if (!budget.IsObject() || budget.IsNull()) {
      throw Napi::TypeError::New(values.Env(), "audio limits must be an object");
    }
    auto object = budget.As<Napi::Object>();
    result.limits = {audioLimit(object, "maxBytes"), audioLimit(object, "maxSamples")};
  }
  struct BorrowedInput {
    lloyal::MediaInput::Kind kind;
    Napi::Value bytes;
    std::vector<Napi::Value> frames;
    OwnedMedia::Video video;
  };
  std::vector<BorrowedInput> borrowed;
  borrowed.reserve(values.Length());
  for (uint32_t i = 0; i < values.Length(); ++i) {
    auto value = values.Get(i);
    BorrowedInput entry{lloyal::MediaInput::Kind::Image, value, {}, {}};
    if (value.IsObject() && !value.IsBuffer() && !value.IsTypedArray()) {
      auto input = value.As<Napi::Object>();
      const auto tag = input.Get("kind");
      if (!tag.IsString()) throw Napi::TypeError::New(values.Env(), kMediaKinds);
      const auto name = tag.As<Napi::String>().Utf8Value();
      if (name == "video") {
        entry.kind = lloyal::MediaInput::Kind::Video;
        const auto frames = videoList(input, "frames", true);
        for (uint32_t k = 0; k < frames.Length(); ++k) entry.frames.push_back(frames.Get(k));
        const auto times = videoList(input, "timestampsMs", true);
        for (uint32_t k = 0; k < times.Length(); ++k) {
          entry.video.timestampsMs.push_back(videoMs(times.Get(k), "video timestampsMs"));
        }
        const auto interval = input.Get("timestampIntervalMs");
        if (!interval.IsUndefined()) {
          entry.video.timestampIntervalMs = videoMs(interval, "video timestampIntervalMs");
        }
        const auto notes = videoList(input, "notes", false);
        for (uint32_t k = 0; k < notes.Length(); ++k) {
          const auto note = notes.Get(k);
          if (!note.IsObject()) throw Napi::TypeError::New(values.Env(), "video notes must be {atMs, text}");
          const auto text = note.As<Napi::Object>().Get("text");
          if (!text.IsString()) throw Napi::TypeError::New(values.Env(), "video note text must be a string");
          entry.video.notes.push_back({videoMs(note.As<Napi::Object>().Get("atMs"), "video note atMs"),
                                       text.As<Napi::String>().Utf8Value()});
        }
      } else if (name == "image" || name == "audio") {
        entry.kind = name == "audio" ? lloyal::MediaInput::Kind::Audio : lloyal::MediaInput::Kind::Image;
        entry.bytes = input.Get("bytes");
      } else {
        throw Napi::TypeError::New(values.Env(), kMediaKinds);
      }
    }
    borrowed.push_back(std::move(entry));
  }
  // Resolve object getters before borrowing byte pointers: a getter can detach
  // another input's ArrayBuffer. No JS runs while these views are copied.
  struct View {
    lloyal::MediaInput::Kind kind;
    std::span<const uint8_t> bytes;
    std::vector<std::span<const uint8_t>> frames;
  };
  std::vector<View> views;
  views.reserve(borrowed.size());
  size_t bytesLeft = result.limits.max_bytes;
  for (const auto& input : borrowed) {
    View view{input.kind, {}, {}};
    if (input.kind == lloyal::MediaInput::Kind::Video) {
      for (const auto& frame : input.frames) view.frames.push_back(mediaBytes(frame));
      views.push_back(std::move(view));
      continue;
    }
    view.bytes = mediaBytes(input.bytes);
    if (input.kind == lloyal::MediaInput::Kind::Audio) {
      if (!result.limits.max_bytes || !result.limits.max_samples) {
        result.error = "audio limits must be positive";
        return result;
      }
      if (view.bytes.size() > bytesLeft) {
        result.error = "audio byte limit exceeded";
        return result;
      }
      bytesLeft -= view.bytes.size();
    }
    views.push_back(std::move(view));
  }
  result.inputs.reserve(views.size());
  for (size_t i = 0; i < views.size(); ++i) {
    OwnedMedia::Input owned{views[i].kind, {views[i].bytes.begin(), views[i].bytes.end()},
                            std::move(borrowed[i].video)};
    for (const auto& frame : views[i].frames) owned.video.frames.emplace_back(frame.begin(), frame.end());
    result.inputs.push_back(std::move(owned));
  }
  for (auto& input : result.inputs) input.video.borrow();
  return result;
}

/**
 * AsyncWorker for multimodal prefill — a marshaller, like its siblings.
 *
 * Owns everything it touches off-thread (prompt strings, copied media bytes,
 * sep tokens) and hands each branch to the kernel as one call. The pipeline
 * itself lives where it belongs: `lloyal::MtmdSource` (mtmd.hpp) produces the
 * segment stream, `BranchStore::decode_segments` places it — rails, positions,
 * logits and cell/slack accounting are all the store's, so no KV state
 * crosses into this layer.
 *
 * Returns per-branch {tokensDecoded, positionAdvance, media}: JS cannot know
 * multimodal token counts (mtmd owns tokenization) and the trace + pressure
 * layers need them; media lists landed {input,p0,p1} spans per input.
 */

class StorePrefillMultimodalWorker : public ContextWorker {
public:
  struct BranchResult {
    int64_t tokensDecoded = 0;
    int64_t positionAdvance = 0;
    std::vector<lloyal::branch::MediaSpan> media;
    /** Empty when this entry landed. Non-empty ⇒ the entry FAILED — either
     *  before its decode ran (bitmap decode, marker/bitmap mismatch: the
     *  branch is untouched) or inside decode_segments. `rc` and `partial`
     *  say which case a decode failure is (see DecodeError in liblloyal):
     *  intact iff the failing call restored state (rc 1 or -1) and nothing
     *  before it landed (!partial); anything else ⇒ prune and replay from
     *  content — pruning an untouched branch is safe. */
    std::string error;
    /** llama_decode's raw return code when the failure carried one (0
     *  otherwise — validation throws never reached llama_decode). */
    int32_t rc = 0;
    /** True when an earlier chunk of this entry landed before the failing
     *  call — the branch is then not intact even when `rc` restored state. */
    bool partial = false;
  };

  StorePrefillMultimodalWorker(Napi::Env env, SessionContext& owner,
                               lloyal::branch::BranchStore& store,
                               mtmd_context* mtmd,
                               int32_t nEmbdInp,
                               std::vector<lloyal::branch::BranchHandle> handles,
                               std::vector<std::vector<llama_token>> sepStorage,
                               std::vector<std::string> prompts,
                               std::vector<OwnedMedia> media)
    : ContextWorker(env, owner), _deferred(env), _store(store), _mtmd(mtmd),
      _nEmbdInp(nEmbdInp), _handles(std::move(handles)),
      _sepStorage(std::move(sepStorage)), _prompts(std::move(prompts)),
      _media(std::move(media)) {}

  // Per-entry isolation, deliberately: a corrupt image in one agent's tool
  // result must not cost its siblings their prefills. Failing the whole call
  // would also lose WHICH entries landed, and the caller needs that to prune
  // exactly the poisoned branches. Only a failure outside the loop (an
  // allocation) can still reject the promise, because then there are no
  // per-entry results to report at all.
  void Execute() override {
    try {
      _results.resize(_handles.size());
    } catch (const std::exception& e) { SetError(e.what()); return; }

    for (size_t i = 0; i < _handles.size(); ++i) {
      try {
        if (!_media[i].error.empty()) throw std::runtime_error(_media[i].error);
        const auto inputs = _media[i].views();
        lloyal::MtmdSource source(
            _mtmd, _prompts[i], inputs,
            std::span<const llama_token>(_sepStorage[i]), _nEmbdInp, _media[i].limits);
        const auto r = _store.decode_segments(_handles[i], source);
        _results[i] = { r.cells, static_cast<int64_t>(r.advance), std::move(r.media), "" };
      } catch (const std::exception& e) {
        const auto* de = dynamic_cast<const lloyal::decode::DecodeError*>(&e);
        _results[i] = { 0, 0, {}, e.what(), de ? de->rc : 0, de ? de->partial : false };
      }
    }
  }

  void OnOK() override {
    Napi::Env env = Env();
    Napi::Array out = Napi::Array::New(env, _results.size());
    for (size_t i = 0; i < _results.size(); ++i) {
      Napi::Object r = Napi::Object::New(env);
      r.Set("tokensDecoded", Napi::Number::New(env, static_cast<double>(_results[i].tokensDecoded)));
      r.Set("positionAdvance", Napi::Number::New(env, static_cast<double>(_results[i].positionAdvance)));
      Napi::Array media = Napi::Array::New(env, _results[i].media.size());
      for (size_t j = 0; j < _results[i].media.size(); ++j) {
        const auto& span = _results[i].media[j];
        Napi::Object m = Napi::Object::New(env);
        m.Set("input", Napi::Number::New(env, span.input));
        m.Set("p0", Napi::Number::New(env, static_cast<double>(span.p0)));
        m.Set("p1", Napi::Number::New(env, static_cast<double>(span.p1)));
        media.Set(static_cast<uint32_t>(j), m);
      }
      r.Set("media", media);
      if (!_results[i].error.empty()) {
        r.Set("error", Napi::String::New(env, _results[i].error));
        if (_results[i].rc != 0) {
          r.Set("rc", Napi::Number::New(env, _results[i].rc));
          r.Set("partial", Napi::Boolean::New(env, _results[i].partial));
        }
      }
      out.Set(static_cast<uint32_t>(i), r);
    }
    _deferred.Resolve(out);
  }
  void OnError(const Napi::Error& err) override { _deferred.Reject(err.Value()); }
  Napi::Promise GetPromise() { return _deferred.Promise(); }

private:
  Napi::Promise::Deferred _deferred;
  lloyal::branch::BranchStore& _store;
  mtmd_context* _mtmd;
  int32_t _nEmbdInp;
  std::vector<lloyal::branch::BranchHandle> _handles;
  std::vector<std::vector<llama_token>> _sepStorage;
  std::vector<std::string> _prompts;
  std::vector<OwnedMedia> _media;
  std::vector<BranchResult> _results;
};

/**
 * AsyncWorker for batch logit scoring (process_chunks)
 * Owns token storage and logit output buffers
 */
class ScoreGroupWorker : public ContextWorker {
public:
  ScoreGroupWorker(Napi::Env env, SessionContext& owner,
                   llama_context* ctx,
                   llama_model* model,
                   int32_t nSeqMax,
                   std::vector<std::vector<llama_token>> tokenStorage)
    : ContextWorker(env, owner), _deferred(env), _ctx(ctx), _model(model),
      _nSeqMax(nSeqMax), _tokenStorage(std::move(tokenStorage)) {}

  void Execute() override {
    try {
      if (static_cast<int32_t>(_tokenStorage.size()) > _nSeqMax) {
        SetError("_scoreGroup: input size " + std::to_string(_tokenStorage.size()) +
                 " exceeds n_seq_max " + std::to_string(_nSeqMax));
        return;
      }

      int32_t n_vocab = lloyal::tokenizer::vocab_size(_model);
      size_t n = _tokenStorage.size();

      _logitsStorage.resize(n);
      std::vector<std::span<const llama_token>> spans(n);
      std::vector<float*> outputs(n);
      for (size_t i = 0; i < n; ++i) {
        _logitsStorage[i].resize(n_vocab);
        spans[i] = _tokenStorage[i];
        outputs[i] = _logitsStorage[i].data();
      }

      lloyal::logits::process_chunks(_ctx, spans, outputs, n_vocab);
    } catch (const std::exception& e) { SetError(e.what()); }
  }

  void OnOK() override {
    Napi::Env env = Env();
    Napi::Array result = Napi::Array::New(env, _logitsStorage.size());
    for (size_t i = 0; i < _logitsStorage.size(); ++i) {
      auto buf = Napi::Float32Array::New(env, _logitsStorage[i].size());
      std::memcpy(buf.Data(), _logitsStorage[i].data(),
                  _logitsStorage[i].size() * sizeof(float));
      result.Set(static_cast<uint32_t>(i), buf);
    }
    _deferred.Resolve(result);
  }

  void OnError(const Napi::Error& err) override { _deferred.Reject(err.Value()); }
  Napi::Promise GetPromise() { return _deferred.Promise(); }

private:
  Napi::Promise::Deferred _deferred;
  llama_context* _ctx;
  llama_model* _model;
  int32_t _nSeqMax;
  std::vector<std::vector<llama_token>> _tokenStorage;
  std::vector<std::vector<float>> _logitsStorage;
};

/**
 * AsyncWorker for JSON schema → GBNF grammar conversion
 * Pure CPU, no shared state — cleanest worker
 */
class JsonSchemaToGrammarWorker : public ContextWorker {
public:
  JsonSchemaToGrammarWorker(Napi::Env env, SessionContext& owner, std::string schemaJson)
    : ContextWorker(env, owner), _deferred(env), _schemaJson(std::move(schemaJson)) {}

  void Execute() override {
    try {
      _result = lloyal::grammar::from_json_schema(_schemaJson);
    } catch (const std::exception& e) { SetError(e.what()); }
  }

  void OnOK() override { _deferred.Resolve(Napi::String::New(Env(), _result)); }
  void OnError(const Napi::Error& err) override { _deferred.Reject(err.Value()); }
  Napi::Promise GetPromise() { return _deferred.Promise(); }

private:
  Napi::Promise::Deferred _deferred;
  std::string _schemaJson;
  std::string _result;
};

// ===== SESSIONCONTEXT IMPLEMENTATION =====

Napi::Object SessionContext::Init(Napi::Env env, Napi::Object exports) {
  Napi::Function func = DefineClass(env, "SessionContext", {
    // ===== CORE =====
    InstanceMethod("tokenToText", &SessionContext::held<&SessionContext::tokenToText>),
    InstanceMethod("tokenToBytes", &SessionContext::held<&SessionContext::tokenToBytes>),
    InstanceMethod("isStopToken", &SessionContext::held<&SessionContext::isStopToken>),
    InstanceMethod("getEogToken", &SessionContext::held<&SessionContext::getEogToken>),
    InstanceMethod("getTurnSeparator", &SessionContext::held<&SessionContext::getTurnSeparator>),

    // ===== PROMPT PREPARATION =====
    InstanceMethod("tokenize", &SessionContext::held<&SessionContext::tokenize>),
    InstanceMethod("tokenizeSync", &SessionContext::held<&SessionContext::tokenizeSync>),
    InstanceMethod("detokenize", &SessionContext::held<&SessionContext::detokenize>),

    // ===== KV CACHE MANAGEMENT =====
    InstanceMethod("kvCacheSize", &SessionContext::held<&SessionContext::kvCacheSize>),
    InstanceMethod("kvCacheRemove", &SessionContext::held<&SessionContext::kvCacheRemove>),
    InstanceMethod("kvCacheSave", &SessionContext::held<&SessionContext::kvCacheSave>),
    InstanceMethod("kvCacheLoad", &SessionContext::held<&SessionContext::kvCacheLoad>),
    InstanceMethod("kvCacheClear", &SessionContext::held<&SessionContext::kvCacheClear>),
    InstanceMethod("clearAndReseed", &SessionContext::held<&SessionContext::clearAndReseed>),
    InstanceMethod("kvCacheWriteFile", &SessionContext::held<&SessionContext::kvCacheWriteFile>),
    InstanceMethod("kvCacheReadFile", &SessionContext::held<&SessionContext::kvCacheReadFile>),

    // ===== KV SEQUENCE OPERATIONS =====
    InstanceMethod("kvSeqCopy", &SessionContext::held<&SessionContext::kvSeqCopy>),
    InstanceMethod("kvSeqKeep", &SessionContext::held<&SessionContext::kvSeqKeep>),
    InstanceMethod("kvSeqPosMax", &SessionContext::held<&SessionContext::kvSeqPosMax>),

    // ===== HELPERS =====
    InstanceMethod("formatChat", &SessionContext::held<&SessionContext::formatChat>),
    InstanceMethod("formatChatSync", &SessionContext::held<&SessionContext::formatChatSync>),
    InstanceMethod("parseChatOutput", &SessionContext::held<&SessionContext::parseChatOutput>),
    InstanceMethod("jsonSchemaToGrammar", &SessionContext::held<&SessionContext::jsonSchemaToGrammar>),
    InstanceMethod("jsonSchemaToGrammarSync", &SessionContext::held<&SessionContext::jsonSchemaToGrammarSync>),
    InstanceMethod("validateChatTemplate", &SessionContext::held<&SessionContext::validateChatTemplate>),

    // ===== EMBEDDING EXTRACTION =====
    InstanceMethod("encode", &SessionContext::held<&SessionContext::encode>),
    InstanceMethod("encodeMultimodal", &SessionContext::held<&SessionContext::encodeMultimodal>),
    InstanceMethod("getEmbeddings", &SessionContext::held<&SessionContext::getEmbeddings>),
    InstanceMethod("getEmbeddingDimension", &SessionContext::held<&SessionContext::getEmbeddingDimension>),
    InstanceMethod("hasPooling", &SessionContext::held<&SessionContext::hasPooling>),

    // ===== LIFECYCLE =====
    InstanceMethod("dispose", &SessionContext::dispose),

    // ===== BRANCH API (internal, wrapped by lib/Branch.ts) =====
    InstanceMethod("_branchCreate", &SessionContext::held<&SessionContext::_branchCreate>),
    InstanceMethod("_branchFork", &SessionContext::held<&SessionContext::_branchFork>),
    InstanceMethod("_branchPrefill", &SessionContext::held<&SessionContext::_branchPrefill>),
    InstanceMethod("_branchSample", &SessionContext::held<&SessionContext::_branchSample>),
    InstanceMethod("_branchAccept", &SessionContext::held<&SessionContext::_branchAccept>),
    InstanceMethod("_branchGetPosition", &SessionContext::held<&SessionContext::_branchGetPosition>),
    InstanceMethod("_branchMaxPosition", &SessionContext::held<&SessionContext::_branchMaxPosition>),
    InstanceMethod("_branchGetPerplexity", &SessionContext::held<&SessionContext::_branchGetPerplexity>),
    InstanceMethod("_branchGetLogits", &SessionContext::held<&SessionContext::_branchGetLogits>),
    InstanceMethod("_branchLogitsAt", &SessionContext::held<&SessionContext::_branchLogitsAt>),
    InstanceMethod("_branchSetLogits", &SessionContext::held<&SessionContext::_branchSetLogits>),
    InstanceMethod("_branchPrune", &SessionContext::held<&SessionContext::_branchPrune>),
    InstanceMethod("_branchPruneSubtree", &SessionContext::held<&SessionContext::_branchPruneSubtree>),
    InstanceMethod("_branchFastForward", &SessionContext::held<&SessionContext::_branchFastForward>),
    InstanceMethod("_branchEvict", &SessionContext::held<&SessionContext::_branchEvict>),
    InstanceMethod("_branchRevision", &SessionContext::held<&SessionContext::_branchRevision>),
    InstanceMethod("_branchLedger", &SessionContext::held<&SessionContext::_branchLedger>),
    InstanceMethod("_branchParent", &SessionContext::held<&SessionContext::_branchParent>),
    InstanceMethod("_branchForkHead", &SessionContext::held<&SessionContext::_branchForkHead>),
    InstanceMethod("_branchChildren", &SessionContext::held<&SessionContext::_branchChildren>),
    InstanceMethod("_branchIsLeaf", &SessionContext::held<&SessionContext::_branchIsLeaf>),
    InstanceMethod("_branchIsActive", &SessionContext::held<&SessionContext::_branchIsActive>),
    InstanceMethod("_branchSamplerChainReseed", &SessionContext::held<&SessionContext::_branchSamplerChainReseed>),
    InstanceMethod("_branchSteer", &SessionContext::held<&SessionContext::_branchSteer>),
    InstanceMethod("_branchClearSteer", &SessionContext::held<&SessionContext::_branchClearSteer>),
    InstanceMethod("_branchSetSamplerParams", &SessionContext::held<&SessionContext::_branchSetSamplerParams>),
    InstanceMethod("_branchSetGrammar", &SessionContext::held<&SessionContext::_branchSetGrammar>),
    InstanceMethod("_branchSetGrammarLazy", &SessionContext::held<&SessionContext::_branchSetGrammarLazy>),
    InstanceMethod("_branchSetGrammarOrder", &SessionContext::held<&SessionContext::_branchSetGrammarOrder>),
    InstanceMethod("_branchModelEntropy", &SessionContext::held<&SessionContext::_branchModelEntropy>),
    InstanceMethod("_branchModelSurprisal", &SessionContext::held<&SessionContext::_branchModelSurprisal>),
    InstanceMethod("_branchGetSamplingPerplexity", &SessionContext::held<&SessionContext::_branchGetSamplingPerplexity>),
    InstanceMethod("_branchSetLogitBias", &SessionContext::held<&SessionContext::_branchSetLogitBias>),
    InstanceMethod("_branchClearLogitBias", &SessionContext::held<&SessionContext::_branchClearLogitBias>),

    // ===== STORE API (internal, wrapped by lib/BranchStore.js) =====
    InstanceMethod("_storeCommit", &SessionContext::held<&SessionContext::_storeCommit>),
    InstanceMethod("_storePrefill", &SessionContext::held<&SessionContext::_storePrefill>),
    InstanceMethod("_storePrefillMultimodal", &SessionContext::held<&SessionContext::_storePrefillMultimodal>),
    InstanceMethod("_cellsMultimodal", &SessionContext::held<&SessionContext::_cellsMultimodal>),
    InstanceMethod("supportsVision", &SessionContext::held<&SessionContext::supportsVision>),
    InstanceMethod("supportsAudio", &SessionContext::held<&SessionContext::supportsAudio>),
    InstanceMethod("audioSampleRate", &SessionContext::held<&SessionContext::audioSampleRate>),
    InstanceMethod("_storeMergeLogits", &SessionContext::held<&SessionContext::_storeMergeLogits>),
    InstanceMethod("_storeRetainOnly", &SessionContext::held<&SessionContext::_storeRetainOnly>),
    InstanceMethod("_storeAvailable", &SessionContext::held<&SessionContext::_storeAvailable>),
    InstanceMethod("_storeKvPressure", &SessionContext::held<&SessionContext::_storeKvPressure>),

    // ===== SCORING API =====
    InstanceMethod("_scoreGroup", &SessionContext::held<&SessionContext::_scoreGroup>),

    // ===== PROPERTIES =====
    InstanceAccessor("vocabSize", &SessionContext::held<&SessionContext::getVocabSize>, nullptr),
    InstanceAccessor("memorySize", &SessionContext::held<&SessionContext::getMemorySize>, nullptr),
    // The decode workspace the next batch needs: a scheduler's floor for the cache.
    InstanceAccessor("nBatch", &SessionContext::held<&SessionContext::getNBatch>, nullptr)
  });

  exports.Set("SessionContext", func);
  return exports;
}

// ===== HELPERS =====

lloyal::metrics::Base SessionContext::parseBase(const std::string& baseStr) {
  if (baseStr == "bits") return lloyal::metrics::Base::Bits;
  return lloyal::metrics::Base::Nats;  // Default (matches metrics.hpp)
}

SessionContext::SessionContext(const Napi::CallbackInfo& info)
  : Napi::ObjectWrap<SessionContext>(info) {
  // Constructor is called by CreateContext factory function
  // Model and context are set externally
}

// Collected only once no worker holds this object (InFlight), so nothing is still using the native state.
SessionContext::~SessionContext() {
  freeNative();
}

SessionContext::InFlight::InFlight(SessionContext& owner)
  : _owner(owner), _self(Napi::Persistent(owner.Value())) {
  ++_owner._inFlight;
}

SessionContext::InFlight::~InFlight() {
  if (--_owner._inFlight == 0 && _owner._disposed) _owner.freeNative();
}

void SessionContext::freeNative() {
  // The branch store drains while the context is still alive; mtmd goes before the model it references.
  if (_context) _branchStore.drain();
  if (_mtmdContext) {
    mtmd_free(_mtmdContext);
    _mtmdContext = nullptr;
  }
  if (_context) {
    llama_free(_context);
    _context = nullptr;
  }
  _model.reset();
  if (_freed) {
    _freed->Resolve(Env().Undefined());
    _freed.reset();
  }
}

void SessionContext::initializeContext(
  std::shared_ptr<llama_model> model,
  llama_context* context,
  int32_t nBatch,
  bool embeddings
) {
  _model = std::move(model);
  _context = context;
  _nBatch = nBatch;
  _embeddings = embeddings;
  _branchStore.init_tenancy(_context);

  std::cerr << "[SessionContext::initializeContext] Initialized:" << std::endl;
  std::cerr << "  Model ptr: " << static_cast<void*>(_model.get()) << std::endl;
  std::cerr << "  Context ptr: " << static_cast<void*>(_context) << std::endl;
  std::cerr << "  Shared refcount: " << _model.use_count() << std::endl;
}

void SessionContext::initializeMultimodal(struct mtmd_context* mtmd) {
  _mtmdContext = mtmd;
  std::cerr << "[SessionContext::initializeMultimodal] mmproj attached"
            << " (vision=" << (mtmd_support_vision(mtmd) ? "yes" : "no")
            << ", audio=" << (mtmd_support_audio(mtmd) ? "yes" : "no") << ")"
            << std::endl;
}

Napi::Value SessionContext::tokenize(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1 || !info[0].IsString()) {
    throw Napi::TypeError::New(env, "Expected (text: string[, addSpecial: boolean])");
  }

  std::string text = info[0].As<Napi::String>().Utf8Value();

  bool addSpecial = true;
  bool addSpecialOverridden = false;
  if (info.Length() >= 2 && info[1].IsBoolean()) {
    addSpecial = info[1].As<Napi::Boolean>().Value();
    addSpecialOverridden = true;
  }

  // Run async
  auto* worker = new TokenizeWorker(env, *this, _model, text, addSpecial, addSpecialOverridden);
  worker->Queue();
  return worker->GetPromise();
}

Napi::Value SessionContext::tokenizeSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1 || !info[0].IsString()) {
    throw Napi::TypeError::New(env, "Expected (text: string[, addSpecial: boolean])");
  }

  std::string text = info[0].As<Napi::String>().Utf8Value();

  bool addSpecial = true;
  bool addSpecialOverridden = false;
  if (info.Length() >= 2 && info[1].IsBoolean()) {
    addSpecial = info[1].As<Napi::Boolean>().Value();
    addSpecialOverridden = true;
  }

  std::vector<llama_token> result;
  if (addSpecialOverridden) {
    const llama_vocab* vocab = llama_model_get_vocab(_model.get());
    result = lloyal::tokenizer::tokenize(vocab, text, addSpecial, true);
  } else {
    result = lloyal::tokenizer::tokenize(_model.get(), text);
  }

  Napi::Array jsTokens = Napi::Array::New(env, result.size());
  for (size_t i = 0; i < result.size(); i++) {
    jsTokens[i] = Napi::Number::New(env, static_cast<double>(result[i]));
  }
  return jsTokens;
}

Napi::Value SessionContext::detokenize(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1 || !info[0].IsArray()) {
    throw Napi::TypeError::New(env, "Expected (tokens: number[])");
  }

  // Extract tokens
  Napi::Array jsTokens = info[0].As<Napi::Array>();
  std::vector<llama_token> tokens;
  tokens.reserve(jsTokens.Length());
  for (uint32_t i = 0; i < jsTokens.Length(); i++) {
    Napi::Value val = jsTokens[i];
    if (!val.IsNumber()) {
      throw Napi::TypeError::New(env, "Token array must contain only numbers");
    }
    tokens.push_back(static_cast<llama_token>(val.As<Napi::Number>().Int32Value()));
  }

  // Run async
  auto* worker = new DetokenizeWorker(env, *this, _model, tokens);
  worker->Queue();
  return worker->GetPromise();
}

Napi::Value SessionContext::tokenToText(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1 || !info[0].IsNumber()) {
    throw Napi::TypeError::New(env, "Expected token ID (number)");
  }

  llama_token token = static_cast<llama_token>(info[0].As<Napi::Number>().Int32Value());

  // Use lloyal detokenize with model overload (optimized for single tokens)
  std::string text = lloyal::tokenizer::detokenize(_model.get(), token, true);

  return Napi::String::New(env, text);
}

Napi::Value SessionContext::tokenToBytes(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1 || !info[0].IsNumber()) {
    throw Napi::TypeError::New(env, "Expected token ID (number)");
  }

  llama_token token = static_cast<llama_token>(info[0].As<Napi::Number>().Int32Value());

  // Byte-level twin of tokenToText. A BPE piece is a byte sequence that can
  // end mid-character, so converting one piece to a JS string can tear
  // multi-byte UTF-8 into U+FFFD. The SDK assembles streamed text from bytes
  // at character boundaries; the binding stays a passthrough.
  std::string text = lloyal::tokenizer::detokenize(_model.get(), token, true);

  return Napi::Buffer<uint8_t>::Copy(
      env, reinterpret_cast<const uint8_t*>(text.data()), text.size());
}

// ===== EMBEDDING EXTRACTION =====

Napi::Value SessionContext::encode(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1 || !info[0].IsArray()) {
    throw Napi::TypeError::New(env, "Expected (tokens: number[])");
  }

  // Extract tokens
  Napi::Array jsTokens = info[0].As<Napi::Array>();
  std::vector<llama_token> tokens;
  tokens.reserve(jsTokens.Length());
  for (uint32_t i = 0; i < jsTokens.Length(); i++) {
    Napi::Value val = jsTokens[i];
    if (!val.IsNumber()) {
      throw Napi::TypeError::New(env, "Token array must contain only numbers");
    }
    tokens.push_back(static_cast<llama_token>(val.As<Napi::Number>().Int32Value()));
  }

  // Run async
  auto* worker = new EncodeWorker(env, *this, _context, tokens, _nBatch);
  worker->Queue();
  return worker->GetPromise();
}

Napi::Value SessionContext::getEmbeddings(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (!_context) {
    throw Napi::Error::New(env, "Context not initialized");
  }

  // Check for optional normalize parameter (default true = L2)
  bool normalize = true;
  if (info.Length() > 0 && info[0].IsBoolean()) {
    normalize = info[0].As<Napi::Boolean>().Value();
  }

  try {
    // Use liblloyal embedding::get
    auto normMode = normalize ? lloyal::embedding::Normalize::L2 : lloyal::embedding::Normalize::None;
    std::vector<float> embeddings = lloyal::embedding::get(_context, normMode);

    // Copy to Float32Array
    Napi::Float32Array result = Napi::Float32Array::New(env, embeddings.size());
    std::memcpy(result.Data(), embeddings.data(), embeddings.size() * sizeof(float));

    return result;
  } catch (const std::exception& e) {
    throw Napi::Error::New(env, e.what());
  }
}

Napi::Value SessionContext::getEmbeddingDimension(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (!_model) {
    throw Napi::Error::New(env, "Model not initialized");
  }

  int32_t dim = lloyal::embedding::dimension(_model.get());
  return Napi::Number::New(env, static_cast<double>(dim));
}

Napi::Value SessionContext::hasPooling(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (!_context) {
    throw Napi::Error::New(env, "Context not initialized");
  }

  bool hasPool = lloyal::embedding::has_pooling(_context);
  return Napi::Boolean::New(env, hasPool);
}

Napi::Value SessionContext::isStopToken(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1 || !info[0].IsNumber()) {
    throw Napi::TypeError::New(env, "Expected token ID (number)");
  }

  llama_token token = static_cast<llama_token>(info[0].As<Napi::Number>().Int32Value());

  // Check if token is end-of-generation (EOS, EOT, etc.) using model overload
  bool isEog = lloyal::tokenizer::is_eog(_model.get(), token);

  return Napi::Boolean::New(env, isEog);
}

Napi::Value SessionContext::getEogToken(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  const llama_vocab* vocab = llama_model_get_vocab(_model.get());
  llama_token eot = llama_vocab_eot(vocab);
  if (eot == LLAMA_TOKEN_NULL) {
    eot = llama_vocab_eos(vocab);  // Fallback: Zephyr-style models use EOS
  }
  if (eot == LLAMA_TOKEN_NULL) {
    throw Napi::Error::New(env, "Model has no EOT or EOS token");
  }
  return Napi::Number::New(env, static_cast<double>(eot));
}

Napi::Value SessionContext::getTurnSeparator(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  // Compute once, cache thereafter
  if (!_turnSeparatorCached) {
    _turnSeparatorCache = lloyal::chat_in::get_turn_separator(_model.get());
    _turnSeparatorCached = true;
  }

  Napi::Array result = Napi::Array::New(env, _turnSeparatorCache.size());
  for (size_t i = 0; i < _turnSeparatorCache.size(); i++) {
    result[i] = Napi::Number::New(env, static_cast<double>(_turnSeparatorCache[i]));
  }
  return result;
}

// Shared helper: parse JS args into FormatInputs
static lloyal::chat_in::FormatInputs parseFormatChatArgs(const Napi::CallbackInfo& info) {
  lloyal::chat_in::FormatInputs inputs;
  inputs.messages_json = info[0].As<Napi::String>().Utf8Value();

  if (info.Length() >= 2) {
    if (info[1].IsString()) {
      inputs.template_override = info[1].As<Napi::String>().Utf8Value();
    } else if (info[1].IsObject()) {
      Napi::Object opts = info[1].As<Napi::Object>();

      if (opts.Has("templateOverride") && opts.Get("templateOverride").IsString()) {
        inputs.template_override = opts.Get("templateOverride").As<Napi::String>().Utf8Value();
      }
      if (opts.Has("tools") && opts.Get("tools").IsString()) {
        inputs.tools_json = opts.Get("tools").As<Napi::String>().Utf8Value();
      }
      if (opts.Has("toolChoice") && opts.Get("toolChoice").IsString()) {
        inputs.tool_choice = opts.Get("toolChoice").As<Napi::String>().Utf8Value();
      }
      if (opts.Has("parallelToolCalls") && opts.Get("parallelToolCalls").IsBoolean()) {
        inputs.parallel_tool_calls = opts.Get("parallelToolCalls").As<Napi::Boolean>().Value();
      }
      if (opts.Has("reasoningFormat") && opts.Get("reasoningFormat").IsString()) {
        inputs.reasoning_format = opts.Get("reasoningFormat").As<Napi::String>().Utf8Value();
      }
      if (opts.Has("enableThinking") && opts.Get("enableThinking").IsBoolean()) {
        inputs.enable_thinking = opts.Get("enableThinking").As<Napi::Boolean>().Value();
      }
      if (opts.Has("jsonSchema") && opts.Get("jsonSchema").IsString()) {
        inputs.json_schema = opts.Get("jsonSchema").As<Napi::String>().Utf8Value();
      }
      if (opts.Has("grammar") && opts.Get("grammar").IsString()) {
        inputs.grammar = opts.Get("grammar").As<Napi::String>().Utf8Value();
      }
      if (opts.Has("addGenerationPrompt") && opts.Get("addGenerationPrompt").IsBoolean()) {
        inputs.add_generation_prompt = opts.Get("addGenerationPrompt").As<Napi::Boolean>().Value();
      }
    }
  }
  return inputs;
}

// Shared helper: marshal FormatResult → Napi::Object. The parser goes out as a
// handle that owns it; nothing of the arena crosses into JS.
static Napi::Object marshalFormatResult(Napi::Env env, lloyal::chat_in::FormatResult&& r) {
  Napi::Object result = Napi::Object::New(env);
  result.Set("prompt", Napi::String::New(env, r.prompt));

  Napi::Array stopTokens = Napi::Array::New(env, r.additional_stops.size());
  for (size_t i = 0; i < r.additional_stops.size(); i++) {
    stopTokens[i] = Napi::String::New(env, r.additional_stops[i]);
  }
  result.Set("stopTokens", stopTokens);

  result.Set("format", Napi::Number::New(env, static_cast<double>(r.format)));
  result.Set("grammar", Napi::String::New(env, r.grammar));
  result.Set("grammarLazy", Napi::Boolean::New(env, r.grammar_lazy));
  result.Set("generationPrompt", Napi::String::New(env, r.generation_prompt));
  result.Set("reasoningFormat", Napi::Number::New(env, static_cast<double>(r.reasoning_format)));
  result.Set("parser", ChatParser::New(env, std::make_shared<const common_peg_arena>(std::move(r.parser))));

  // Thinking, as the template declares it — so a caller reading a raw stream never has to guess one model's
  // tags (`</think>` for Qwen, `[/THINK]` for Magistral, a channel marker for gpt-oss).
  result.Set("supportsThinking", Napi::Boolean::New(env, r.supports_thinking));
  result.Set("thinkingStartTag", Napi::String::New(env, r.thinking_start_tag));
  Napi::Array endTags = Napi::Array::New(env, r.thinking_end_tags.size());
  for (size_t i = 0; i < r.thinking_end_tags.size(); i++) {
    endTags[i] = Napi::String::New(env, r.thinking_end_tags[i]);
  }
  result.Set("thinkingEndTags", endTags);

  Napi::Array triggers = Napi::Array::New(env, r.grammar_triggers.size());
  for (size_t i = 0; i < r.grammar_triggers.size(); i++) {
    Napi::Object trigger = Napi::Object::New(env);
    trigger.Set("type", Napi::Number::New(env, static_cast<double>(r.grammar_triggers[i].type)));
    trigger.Set("value", Napi::String::New(env, r.grammar_triggers[i].value));
    trigger.Set("token", Napi::Number::New(env, static_cast<double>(r.grammar_triggers[i].token)));
    triggers[i] = trigger;
  }
  result.Set("grammarTriggers", triggers);

  Napi::Array preserved = Napi::Array::New(env, r.preserved_tokens.size());
  for (size_t i = 0; i < r.preserved_tokens.size(); i++) {
    preserved[i] = Napi::String::New(env, r.preserved_tokens[i]);
  }
  result.Set("preservedTokens", preserved);

  return result;
}

Napi::Value SessionContext::formatChat(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1 || !info[0].IsString()) {
    throw Napi::TypeError::New(env, "Expected (messagesJson: string[, options: object])");
  }

  auto inputs = parseFormatChatArgs(info);
  auto* worker = new FormatChatWorker(env, *this, _model, inputs);
  worker->Queue();
  return worker->GetPromise();
}

Napi::Value SessionContext::formatChatSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1 || !info[0].IsString()) {
    throw Napi::TypeError::New(env, "Expected (messagesJson: string[, options: object])");
  }

  auto inputs = parseFormatChatArgs(info);
  lloyal::chat_in::FormatResult result = lloyal::chat_in::format(_model.get(), inputs);
  if (result.prompt.empty()) {
    throw Napi::Error::New(env, "Chat template formatting failed");
  }
  return marshalFormatResult(env, std::move(result));
}

Napi::Value SessionContext::kvCacheSize(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (!_context) {
    throw Napi::Error::New(env, "Context not initialized");
  }

  // Extract optional sequenceId parameter (defaults to 0)
  // Pattern matches HybridSessionContext.cpp:573-583
  llama_seq_id sequenceId = 0;
  if (info.Length() > 0 && info[0].IsNumber()) {
    sequenceId = parseSeqId(info[0], "kvCacheSize");
  }

  // Get max position in KV cache for specified sequence
  // Returns -1 if empty (not 0!)
  llama_pos max_pos = lloyal::kv::pos_max(_context, sequenceId);

  return Napi::Number::New(env, static_cast<double>(max_pos));
}

Napi::Value SessionContext::dispose(const Napi::CallbackInfo& info) {
  if (!_disposed) {
    _disposed = true;
    _freed.emplace(Napi::Promise::Deferred::New(info.Env()));
    _freedPromise = Napi::Persistent(_freed->Promise());
    if (_inFlight == 0) freeNative();
  }
  return _freedPromise.Value();
}

Napi::Value SessionContext::getNBatch(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();
  return Napi::Number::New(env, static_cast<double>(_nBatch));
}

Napi::Value SessionContext::getVocabSize(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  // Use model overload
  return Napi::Number::New(env, static_cast<double>(lloyal::tokenizer::vocab_size(_model.get())));
}

// ===== KV SEQUENCE OPERATIONS =====

Napi::Value SessionContext::kvSeqCopy(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 2) {
    throw Napi::TypeError::New(env, "Expected (srcSeqId: number, dstSeqId: number[, p0: number, p1: number])");
  }

  llama_seq_id src = parseSeqId(info[0], "kvSeqCopy");
  llama_seq_id dst = parseSeqId(info[1], "kvSeqCopy");
  llama_pos p0 = info.Length() > 2 ? parsePosition(info[2], "kvSeqCopy") : 0;
  llama_pos p1 = info.Length() > 3 ? parsePosition(info[3], "kvSeqCopy") : -1;

  lloyal::kv::seq_cp(_context, src, dst, p0, p1);
  return env.Undefined();
}

Napi::Value SessionContext::kvSeqKeep(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1) {
    throw Napi::TypeError::New(env, "Expected (seqId)");
  }

  llama_seq_id seq = parseSeqId(info[0], "kvSeqKeep");
  lloyal::kv::seq_keep(_context, seq);
  return env.Undefined();
}

Napi::Value SessionContext::kvSeqPosMax(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1) {
    throw Napi::TypeError::New(env, "Expected (seqId)");
  }

  llama_seq_id seq = parseSeqId(info[0], "kvSeqPosMax");
  llama_pos pos = lloyal::kv::pos_max(_context, seq);
  return Napi::Number::New(env, static_cast<double>(pos));
}

Napi::Value SessionContext::getMemorySize(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (!_context || !_model) {
    return Napi::Number::New(env, 0.0);
  }

  // Return model size as memory usage estimate
  // Pattern matches HybridSessionContext.cpp:103-106 (placeholder approach)
  // More precise KV cache tracking would require llama.cpp API additions
  size_t modelSize = 0;
  if (_model) {
    modelSize = llama_model_size(_model.get());
  }

  return Napi::Number::New(env, static_cast<double>(modelSize));
}

Napi::Value SessionContext::jsonSchemaToGrammar(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1 || !info[0].IsString()) {
    throw Napi::TypeError::New(env, "Expected (schemaJson: string)");
  }

  std::string schemaJson = info[0].As<Napi::String>().Utf8Value();

  auto* worker = new JsonSchemaToGrammarWorker(env, *this, std::move(schemaJson));
  worker->Queue();
  return worker->GetPromise();
}

Napi::Value SessionContext::jsonSchemaToGrammarSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1 || !info[0].IsString()) {
    throw Napi::TypeError::New(env, "Expected (schemaJson: string)");
  }

  std::string schemaJson = info[0].As<Napi::String>().Utf8Value();
  std::string result = lloyal::grammar::from_json_schema(schemaJson);
  return Napi::String::New(env, result);
}

Napi::Value SessionContext::validateChatTemplate(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1 || !info[0].IsString()) {
    throw Napi::TypeError::New(env, "Expected (templateString: string)");
  }

  std::string templateString = info[0].As<Napi::String>().Utf8Value();

  // Create AsyncWorker for validation
  class ValidateChatTemplateWorker : public ContextWorker {
  public:
    ValidateChatTemplateWorker(Napi::Env env, SessionContext& owner, const std::string& templateStr)
      : ContextWorker(env, owner), _deferred(env), _templateString(templateStr) {}

    void Execute() override {
      // Use lloyal::chat_in from liblloyal (handles error logging)
      // Pattern matches HybridSessionContext.cpp:365-372
      _result = lloyal::chat_in::validate(_templateString);
    }

    void OnOK() override {
      _deferred.Resolve(Napi::Boolean::New(Env(), _result));
    }

    void OnError(const Napi::Error& err) override {
      _deferred.Reject(err.Value());
    }

    Napi::Promise GetPromise() { return _deferred.Promise(); }

  private:
    Napi::Promise::Deferred _deferred;
    std::string _templateString;
    bool _result = false;
  };

  auto* worker = new ValidateChatTemplateWorker(env, *this, templateString);
  worker->Queue();
  return worker->GetPromise();
}

// ===== CHAT OUTPUT PARSING =====

// Parsing is pure: it reads the output and the parser handle, never the model
// or the context, so it is allowed after dispose — a consumer settling the last
// turns of a context it has already released still parses them.
Napi::Value SessionContext::parseChatOutput(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  // Args: output (string), format (number), options? (object)
  if (info.Length() < 2 || !info[0].IsString() || !info[1].IsNumber()) {
    throw Napi::TypeError::New(env, "Expected (output: string, format: number[, options: object])");
  }

  std::string output = info[0].As<Napi::String>().Utf8Value();
  auto format = static_cast<common_chat_format>(info[1].As<Napi::Number>().Int32Value());

  // Optional params. How reasoning is parsed was decided when the parser was
  // built, from the reasoning format the template was applied with.
  bool is_partial = false;
  std::string generation_prompt;
  std::shared_ptr<const common_peg_arena> parser;

  if (info.Length() >= 3 && info[2].IsObject()) {
    Napi::Object opts = info[2].As<Napi::Object>();

    if (opts.Has("isPartial") && opts.Get("isPartial").IsBoolean()) {
      is_partial = opts.Get("isPartial").As<Napi::Boolean>().Value();
    }
    if (opts.Has("generationPrompt") && opts.Get("generationPrompt").IsString()) {
      generation_prompt = opts.Get("generationPrompt").As<Napi::String>().Utf8Value();
    }
    // The parser is the handle formatChat returned, and nothing else: a key, a
    // plain object or another native object is refused before anything is
    // read through it. A format with no tools or schema builds a parser all the
    // same, so the handle is never optional for a formatted prompt; an absent
    // one parses the output as plain content.
    Napi::Value given = opts.Get("parser");
    if (!given.IsUndefined() && !given.IsNull()) {
      parser = ChatParser::arenaOf(given);
      if (!parser) {
        throw Napi::TypeError::New(env, "parseChatOutput: parser must be the handle formatChat returned");
      }
    }
  }

  static const common_peg_arena kNoParser{};
  // Synchronous — parsing is fast, no I/O
  auto result = lloyal::chat_out::parse(output, format, is_partial, generation_prompt, parser ? *parser : kNoParser);

  // Build return object
  Napi::Object obj = Napi::Object::New(env);
  obj.Set("content", Napi::String::New(env, result.content));
  obj.Set("reasoningContent", Napi::String::New(env, result.reasoning_content));

  Napi::Array toolCalls = Napi::Array::New(env, result.tool_calls.size());
  for (size_t i = 0; i < result.tool_calls.size(); i++) {
    Napi::Object tc = Napi::Object::New(env);
    tc.Set("name", Napi::String::New(env, result.tool_calls[i].name));
    tc.Set("arguments", Napi::String::New(env, result.tool_calls[i].arguments));
    tc.Set("id", Napi::String::New(env, result.tool_calls[i].id));
    toolCalls[i] = tc;
  }
  obj.Set("toolCalls", toolCalls);

  return obj;
}

// ===== KV CACHE OPERATIONS =====
// Pattern matches HybridSessionContext.cpp:550-642

Napi::Value SessionContext::kvCacheRemove(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 3 || !info[0].IsNumber() || !info[1].IsNumber() || !info[2].IsNumber()) {
    throw Napi::TypeError::New(env, "Expected (sequenceId: number, start: number, end: number)");
  }

  double sequenceId = info[0].As<Napi::Number>().DoubleValue();
  double start = info[1].As<Napi::Number>().DoubleValue();
  double end = info[2].As<Napi::Number>().DoubleValue();

  auto* worker = new KVCacheRemoveWorker(env, *this, _context, sequenceId, start, end);
  worker->Queue();
  return worker->GetPromise();
}

Napi::Value SessionContext::kvCacheSave(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  // Extract optional sequenceId parameter (defaults to 0)
  double sequenceId = 0.0;
  if (info.Length() > 0 && info[0].IsNumber()) {
    sequenceId = info[0].As<Napi::Number>().DoubleValue();
  }

  auto* worker = new KVCacheSaveWorker(env, *this, _context, sequenceId);
  worker->Queue();
  return worker->GetPromise();
}

Napi::Value SessionContext::kvCacheLoad(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 2 || !info[0].IsNumber() || !info[1].IsBuffer()) {
    throw Napi::TypeError::New(env, "Expected (sequenceId: number, state: Buffer)");
  }

  double sequenceId = info[0].As<Napi::Number>().DoubleValue();
  Napi::Buffer<uint8_t> stateBuffer = info[1].As<Napi::Buffer<uint8_t>>();

  auto* worker = new KVCacheLoadWorker(env, *this, _context, sequenceId, stateBuffer.Data(), stateBuffer.Length());
  worker->Queue();
  return worker->GetPromise();
}

Napi::Value SessionContext::kvCacheClear(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  auto* worker = new KVCacheClearWorker(env, *this, _context);
  worker->Queue();
  return worker->GetPromise();
}

Napi::Value SessionContext::clearAndReseed(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  // Args: sinks (Array<number>), tail (Array<number>)
  if (info.Length() < 2 || !info[0].IsArray() || !info[1].IsArray()) {
    throw Napi::TypeError::New(env, "Expected (sinks: number[], tail: number[])");
  }

  // Extract sinks array
  Napi::Array jsSinks = info[0].As<Napi::Array>();
  std::vector<llama_token> sinks;
  sinks.reserve(jsSinks.Length());
  for (uint32_t i = 0; i < jsSinks.Length(); i++) {
    Napi::Value val = jsSinks.Get(i);
    if (!val.IsNumber()) {
      throw Napi::TypeError::New(env, "sinks array must contain only numbers");
    }
    sinks.push_back(static_cast<llama_token>(val.As<Napi::Number>().Int32Value()));
  }

  // Extract tail array
  Napi::Array jsTail = info[1].As<Napi::Array>();
  std::vector<llama_token> tail;
  tail.reserve(jsTail.Length());
  for (uint32_t i = 0; i < jsTail.Length(); i++) {
    Napi::Value val = jsTail.Get(i);
    if (!val.IsNumber()) {
      throw Napi::TypeError::New(env, "tail array must contain only numbers");
    }
    tail.push_back(static_cast<llama_token>(val.As<Napi::Number>().Int32Value()));
  }

  auto* worker = new ClearAndReseedWorker(env, *this, _context, std::move(sinks), std::move(tail), _nBatch);
  worker->Queue();
  return worker->GetPromise();
}

Napi::Value SessionContext::kvCacheWriteFile(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  // Args: sequenceId, filepath, tokens
  if (info.Length() < 3 || !info[0].IsNumber() || !info[1].IsString() || !info[2].IsArray()) {
    throw Napi::TypeError::New(env, "Expected (sequenceId: number, filepath: string, tokens: number[])");
  }

  llama_seq_id seq = static_cast<llama_seq_id>(info[0].As<Napi::Number>().Int32Value());
  std::string filepath = info[1].As<Napi::String>().Utf8Value();

  // Extract tokens
  Napi::Array jsTokens = info[2].As<Napi::Array>();
  std::vector<llama_token> tokens;
  tokens.reserve(jsTokens.Length());
  for (uint32_t i = 0; i < jsTokens.Length(); i++) {
    Napi::Value val = jsTokens.Get(i);
    tokens.push_back(static_cast<llama_token>(val.As<Napi::Number>().Int32Value()));
  }

  auto* worker = new KVCacheWriteFileWorker(env, *this, _context, seq, filepath, std::move(tokens));
  worker->Queue();
  return worker->GetPromise();
}

Napi::Value SessionContext::kvCacheReadFile(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  // Args: sequenceId, filepath
  if (info.Length() < 2 || !info[0].IsNumber() || !info[1].IsString()) {
    throw Napi::TypeError::New(env, "Expected (sequenceId: number, filepath: string)");
  }

  llama_seq_id seq = static_cast<llama_seq_id>(info[0].As<Napi::Number>().Int32Value());
  std::string filepath = info[1].As<Napi::String>().Utf8Value();

  auto* worker = new KVCacheReadFileWorker(env, *this, _context, seq, filepath);
  worker->Queue();
  return worker->GetPromise();
}

// ===== SCORING API =====

Napi::Value SessionContext::_scoreGroup(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1 || !info[0].IsArray()) {
    throw Napi::Error::New(env, "_scoreGroup requires (tokenArrays: number[][])");
  }

  Napi::Array jsTokenArrays = info[0].As<Napi::Array>();
  uint32_t n = jsTokenArrays.Length();

  if (n == 0) {
    auto deferred = Napi::Promise::Deferred::New(env);
    deferred.Resolve(Napi::Array::New(env, 0));
    return deferred.Promise();
  }

  std::vector<std::vector<llama_token>> tokenStorage(n);
  for (uint32_t i = 0; i < n; i++) {
    Napi::Array jsArr = jsTokenArrays.Get(i).As<Napi::Array>();
    uint32_t len = jsArr.Length();
    tokenStorage[i].resize(len);
    for (uint32_t j = 0; j < len; j++) {
      tokenStorage[i][j] = static_cast<llama_token>(
        jsArr.Get(j).As<Napi::Number>().Int32Value());
    }
  }

  int32_t nSeqMax = static_cast<int32_t>(llama_n_seq_max(_context));
  auto* worker = new ScoreGroupWorker(env, *this, _context, _model.get(), nSeqMax, std::move(tokenStorage));
  worker->Queue();
  return worker->GetPromise();
}

// ===== FACTORY FUNCTION =====

Napi::Value CreateContext(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1 || !info[0].IsObject()) {
    throw Napi::TypeError::New(env, "Expected options object");
  }

  Napi::Object options = info[0].As<Napi::Object>();

  // Extract modelPath (required)
  if (!options.Has("modelPath") || !options.Get("modelPath").IsString()) {
    throw Napi::TypeError::New(env, "options.modelPath is required");
  }
  std::string modelPath = options.Get("modelPath").As<Napi::String>().Utf8Value();

  // Extract nCtx (optional, use liblloyal defaults)
  int32_t nCtx = lloyal::defaults::N_CTX;
  if (options.Has("nCtx") && options.Get("nCtx").IsNumber()) {
    nCtx = options.Get("nCtx").As<Napi::Number>().Int32Value();
  }

  // Extract nBatch (optional, default N_BATCH_INIT = 512)
  int32_t nBatch = lloyal::defaults::N_BATCH_INIT;
  if (options.Has("nBatch") && options.Get("nBatch").IsNumber()) {
    nBatch = options.Get("nBatch").As<Napi::Number>().Int32Value();
  }

  // Extract nThreads (optional, 0 = auto)
  int32_t nThreads = 0;  // 0 = llama.cpp auto-detects
  if (options.Has("nThreads") && options.Get("nThreads").IsNumber()) {
    nThreads = options.Get("nThreads").As<Napi::Number>().Int32Value();
  }

  // Extract embeddings mode (optional, default false)
  bool embeddingsMode = false;
  if (options.Has("embeddings") && options.Get("embeddings").IsBoolean()) {
    embeddingsMode = options.Get("embeddings").As<Napi::Boolean>().Value();
  }

  // Extract pooling type (optional, default MEAN for embeddings, NONE otherwise)
  // 0 = NONE, 1 = MEAN, 2 = CLS, 3 = LAST
  int32_t poolingType = embeddingsMode ? 1 : 0;  // Default to MEAN for embedding contexts
  if (options.Has("poolingType") && options.Get("poolingType").IsNumber()) {
    poolingType = options.Get("poolingType").As<Napi::Number>().Int32Value();
  }

  // Extract nSeqMax (optional, default 1)
  // Set > 1 to enable multiple independent KV cache sequences (kvSeqCopy, etc.)
  // NOTE: When sequences share a common prefix, kv_unified=true (default) is optimal.
  //       If sequences don't share a prefix, consider setting kv_unified=false for perf.
  int32_t nSeqMax = 1;
  if (options.Has("nSeqMax") && options.Get("nSeqMax").IsNumber()) {
    nSeqMax = options.Get("nSeqMax").As<Napi::Number>().Int32Value();
  }

  // Extract typeK (optional, default F16)
  ggml_type typeK = GGML_TYPE_F16;
  if (options.Has("typeK") && options.Get("typeK").IsString()) {
    std::string s = options.Get("typeK").As<Napi::String>().Utf8Value();
    ggml_type t = lloyal::kv::cache_type::from_str(s);
    if (t == GGML_TYPE_COUNT) {
      throw Napi::Error::New(env, "Unsupported typeK: " + s);
    }
    typeK = t;
  }

  // Extract typeV (optional, default F16)
  ggml_type typeV = GGML_TYPE_F16;
  if (options.Has("typeV") && options.Get("typeV").IsString()) {
    std::string s = options.Get("typeV").As<Napi::String>().Utf8Value();
    ggml_type t = lloyal::kv::cache_type::from_str(s);
    if (t == GGML_TYPE_COUNT) {
      throw Napi::Error::New(env, "Unsupported typeV: " + s);
    }
    typeV = t;
  }

  // Extract mmprojPath (optional — enables multimodal input via mtmd)
  std::string mmprojPath;
  if (options.Has("mmprojPath") && options.Get("mmprojPath").IsString()) {
    mmprojPath = options.Get("mmprojPath").As<Napi::String>().Utf8Value();
  }

  // Extract image token budget overrides (optional; -1 = model metadata).
  // Per-image/per-frame token budgeting — pass-through to mtmd_context_params.
  int32_t imageMinTokens = -1;
  if (options.Has("imageMinTokens") && options.Get("imageMinTokens").IsNumber()) {
    imageMinTokens = options.Get("imageMinTokens").As<Napi::Number>().Int32Value();
  }
  int32_t imageMaxTokens = -1;
  if (options.Has("imageMaxTokens") && options.Get("imageMaxTokens").IsNumber()) {
    imageMaxTokens = options.Get("imageMaxTokens").As<Napi::Number>().Int32Value();
  }

  // Ensure llama backend is initialized on main thread (thread-safe, once)
  BackendManager::ensureInitialized();

  // Normalize and validate path BEFORE queuing async work
  std::string fsPath = liblloyal_node::FileSystem::normalizePath(modelPath);
  if (fsPath != modelPath) {
    std::cerr << "[CreateContext] Normalized " << modelPath << " → " << fsPath << std::endl;
  }

  if (!liblloyal_node::FileSystem::exists(fsPath)) {
    std::cerr << "[CreateContext] File does not exist: " << fsPath << std::endl;
    throw Napi::Error::New(env, "Model file not found: " + fsPath);
  }

  size_t fileSize = liblloyal_node::FileSystem::getSize(fsPath);
  std::cerr << "[CreateContext] File validated: " << fsPath << " (" << fileSize << " bytes)" << std::endl;

  // Load model on main thread
  std::cerr << "[CreateContext] Loading model..." << std::endl;

  llama_model_params model_params = llama_model_default_params();
  // -1 = offload all layers to GPU (auto-detect), 0 = CPU only
  model_params.n_gpu_layers = -1;

  std::cerr << "[CreateContext] Acquiring from ModelRegistry..." << std::endl;
  auto sharedModel = lloyal::ModelRegistry::acquire(fsPath, model_params);

  if (!sharedModel) {
    throw Napi::Error::New(env, "Failed to load model from " + fsPath);
  }

  std::cerr << "[CreateContext] Model loaded (refcount: " << sharedModel.use_count() << ")" << std::endl;

  // Create context
  llama_context_params ctx_params = llama_context_default_params();
  ctx_params.n_ctx = static_cast<uint32_t>(nCtx);
  ctx_params.n_batch = static_cast<uint32_t>(nBatch);
  ctx_params.n_ubatch = static_cast<uint32_t>(nBatch);
  ctx_params.n_threads = static_cast<uint32_t>(nThreads);
  ctx_params.n_seq_max = static_cast<uint32_t>(nSeqMax);
  ctx_params.type_k = typeK;
  ctx_params.type_v = typeV;
  ctx_params.kv_unified = true;  // Share KV across sequences (efficient for branching)

  // Apply embedding-specific params
  ctx_params.embeddings = embeddingsMode;
  ctx_params.pooling_type = static_cast<enum llama_pooling_type>(poolingType);

  std::cerr << "[CreateContext] Creating context (embeddings=" << embeddingsMode
            << ", pooling=" << poolingType << ")..." << std::endl;
  llama_context* ctx = llama_init_from_model(sharedModel.get(), ctx_params);

  if (!ctx) {
    throw Napi::Error::New(env, "Failed to create context");
  }

  std::cerr << "[CreateContext] Context created successfully" << std::endl;

  // ctx and mtmdCtx stay RAW until initializeContext/initializeMultimodal take
  // ownership. Everything between here and there can throw — a missing mmproj,
  // a failed projector load, ctor.New({}), Unwrap — and each would leak. The
  // guard makes cleanup unconditional; release by nulling once ownership moves.
  struct NativeHandles {
    llama_context* ctx  = nullptr;
    mtmd_context*  mtmd = nullptr;
    ~NativeHandles() {
      if (mtmd) mtmd_free(mtmd);
      if (ctx)  llama_free(ctx);
    }
  } owned;
  owned.ctx = ctx;

  // Load the mmproj (multimodal projector) BEFORE the model shared_ptr is
  // moved into the instance — mtmd_init_from_file validates the projector's
  // output dim against the text model and holds a model reference. Fail
  // loud: a configured mmproj that cannot load must never silently degrade
  // to text-only.
  mtmd_context* mtmdCtx = nullptr;
  if (!mmprojPath.empty()) {
    std::string fsMmprojPath = liblloyal_node::FileSystem::normalizePath(mmprojPath);
    if (!liblloyal_node::FileSystem::exists(fsMmprojPath)) {
      throw Napi::Error::New(env, "mmproj file not found: " + fsMmprojPath);
    }
    mtmd_context_params mparams = mtmd_context_params_default();
    mparams.print_timings = false;
    if (nThreads > 0) mparams.n_threads = nThreads;
    if (imageMinTokens > 0) mparams.image_min_tokens = imageMinTokens;
    if (imageMaxTokens > 0) mparams.image_max_tokens = imageMaxTokens;
    std::cerr << "[CreateContext] Loading mmproj: " << fsMmprojPath << std::endl;
    mtmdCtx = mtmd_init_from_file(fsMmprojPath.c_str(), sharedModel.get(), mparams);
    if (!mtmdCtx) {
      throw Napi::Error::New(env,
        "Failed to load mmproj (unsupported projector or corrupt file): " + fsMmprojPath);
    }
    owned.mtmd = mtmdCtx;
  }

  // Create SessionContext instance
  Napi::Function ctor = env.GetInstanceData<AddonData>()->contextCtor.Value();
  Napi::Object instance = ctor.New({});
  SessionContext* obj = SessionContext::Unwrap(instance);

  // Initialize
  obj->initializeContext(std::move(sharedModel), ctx, nBatch, embeddingsMode);
  owned.ctx = nullptr;   // ownership transferred
  if (mtmdCtx) {
    obj->initializeMultimodal(mtmdCtx);
    owned.mtmd = nullptr;
  }

  std::cerr << "[CreateContext] SessionContext initialized" << std::endl;
  return instance;
}

// ===== BRANCH API IMPLEMENTATION =====

Napi::Value SessionContext::_branchCreate(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1) {
    throw Napi::Error::New(env, "_branchCreate requires (position[, params[, nBatch[, grammar]]])");
  }

  auto position = parsePosition(info[0], "_branchCreate");

  // Extract sampling params from JS object (optional 2nd arg)
  LloyalSamplingParams params;
  if (info.Length() >= 2 && info[1].IsObject()) {
    params = adaptSamplingParamsFromJS(info[1].As<Napi::Object>());
  }

  // Per-branch nBatch override (optional 3rd arg), falls back to context default
  int32_t nBatch = _nBatch;
  if (info.Length() >= 3 && info[2].IsNumber()) {
    nBatch = info[2].As<Napi::Number>().Int32Value();
  }

  // Grammar string (optional 4th arg)
  const char* grammar_str = nullptr;
  std::string grammar_storage;
  if (info.Length() >= 4 && info[3].IsString()) {
    grammar_storage = info[3].As<Napi::String>().Utf8Value();
    grammar_str = grammar_storage.c_str();
  }

  // Create branch — seq_id allocated internally by tenancy
  auto handle = lloyal::branch::create(
    _context,
    _model.get(),
    _branchStore,
    position,
    params,
    nBatch,
    grammar_str
  );

  if (handle == lloyal::branch::INVALID_HANDLE) {
    throw Napi::Error::New(env, "Failed to create branch");
  }

  return Napi::Number::New(env, handle);
}

Napi::Value SessionContext::_branchFork(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1) {
    throw Napi::Error::New(env, "_branchFork requires (handle, cloneLogits?)");
  }

  auto handle = parseBranchHandle(info[0], "branch");

  lloyal::branch::ForkOpts opts;
  if (info.Length() >= 2 && info[1].IsBoolean()) {
    opts.clone_logits = info[1].As<Napi::Boolean>().Value();
  }

  auto newHandle = lloyal::branch::fork(handle, _branchStore, opts);

  if (newHandle == lloyal::branch::INVALID_HANDLE) {
    throw Napi::Error::New(env, "Failed to fork branch");
  }

  return Napi::Number::New(env, newHandle);
}

// Bulk-decode tokens into a branch's KV cache and capture final logits.
// Wrapped by Branch.prefill() on the JS side.
Napi::Value SessionContext::_branchPrefill(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 2 || !info[1].IsArray()) {
    throw Napi::Error::New(env, "_branchPrefill requires (handle, tokens[])");
  }

  auto handle = parseBranchHandle(info[0], "branch");

  Napi::Array jsTokens = info[1].As<Napi::Array>();
  std::vector<llama_token> tokens;
  tokens.reserve(jsTokens.Length());
  for (uint32_t i = 0; i < jsTokens.Length(); i++) {
    tokens.push_back(static_cast<llama_token>(jsTokens.Get(i).As<Napi::Number>().Int32Value()));
  }

  if (tokens.empty()) {
    auto deferred = Napi::Promise::Deferred::New(env);
    deferred.Resolve(env.Undefined());
    return deferred.Promise();
  }

  auto* worker = new BranchPrefillWorker(env, *this, _branchStore, handle, std::move(tokens));
  worker->Queue();
  return worker->GetPromise();
}

Napi::Value SessionContext::_branchSample(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1) {
    throw Napi::Error::New(env, "_branchSample requires (handle)");
  }

  auto handle = parseBranchHandle(info[0], "branch");
  auto token = lloyal::branch::sample(handle, _branchStore);

  return Napi::Number::New(env, token);
}

Napi::Value SessionContext::_branchAccept(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 2) {
    throw Napi::Error::New(env, "_branchAccept requires (handle, token)");
  }

  auto handle = parseBranchHandle(info[0], "branch");
  auto token = static_cast<llama_token>(info[1].As<Napi::Number>().Int32Value());

  lloyal::branch::accept_token(handle, token, _branchStore);

  return env.Undefined();
}


Napi::Value SessionContext::_branchGetPosition(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1) {
    throw Napi::Error::New(env, "_branchGetPosition requires (handle)");
  }

  auto handle = parseBranchHandle(info[0], "branch");
  auto position = lloyal::branch::get_position(handle, _branchStore);

  return Napi::Number::New(env, position);
}

Napi::Value SessionContext::_branchMaxPosition(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1) {
    throw Napi::Error::New(env, "_branchMaxPosition requires (handle)");
  }

  auto handle = parseBranchHandle(info[0], "branch");
  auto position = lloyal::branch::get_max_position(handle, _branchStore);

  return Napi::Number::New(env, position);
}

Napi::Value SessionContext::_branchGetPerplexity(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1) {
    throw Napi::Error::New(env, "_branchGetPerplexity requires (handle)");
  }

  auto handle = parseBranchHandle(info[0], "branch");
  auto ppl = lloyal::branch::get_perplexity(handle, _branchStore);

  return Napi::Number::New(env, ppl);
}

Napi::Value SessionContext::_branchGetLogits(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1) {
    throw Napi::Error::New(env, "_branchGetLogits requires (handle)");
  }

  auto handle = parseBranchHandle(info[0], "branch");
  const float* logits = lloyal::branch::get_logits(handle, _branchStore);

  if (!logits) {
    throw Napi::Error::New(env, "_branchGetLogits: no logits captured");
  }

  int n_vocab = lloyal::branch::get_n_vocab(handle, _branchStore);
  Napi::Float32Array result = Napi::Float32Array::New(env, n_vocab);
  std::memcpy(result.Data(), logits, n_vocab * sizeof(float));

  return result;
}

// Read a few logit values at vocab indices, without copying n_vocab floats out.
// Wrapped by Branch.logitsAt() (added in R1) for use by rerank yes/no probe,
// entailment scoring, semantic-entropy reads.
Napi::Value SessionContext::_branchLogitsAt(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 2 || !info[1].IsTypedArray()) {
    throw Napi::Error::New(env, "_branchLogitsAt requires (handle, Int32Array)");
  }

  Napi::TypedArray ta = info[1].As<Napi::TypedArray>();
  if (ta.TypedArrayType() != napi_int32_array) {
    throw Napi::TypeError::New(env, "_branchLogitsAt: indices must be Int32Array");
  }

  auto handle = parseBranchHandle(info[0], "branch");
  Napi::Int32Array indices = ta.As<Napi::Int32Array>();
  size_t n = indices.ElementLength();

  Napi::Float32Array result = Napi::Float32Array::New(env, n);

  try {
    lloyal::branch::get_logits_at(
        handle,
        std::span<const int32_t>(indices.Data(), n),
        std::span<float>(result.Data(), n),
        _branchStore);
  } catch (const std::runtime_error& e) {
    // Bounds-check failures surface as RangeError so JS callers get a typed exception.
    throw Napi::RangeError::New(env, e.what());
  }

  return result;
}

Napi::Value SessionContext::_branchSetLogits(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 2 || !info[1].IsTypedArray()) {
    throw Napi::Error::New(env, "_branchSetLogits requires (handle, Float32Array)");
  }

  auto handle = parseBranchHandle(info[0], "branch");

  Napi::TypedArray ta = info[1].As<Napi::TypedArray>();
  if (ta.TypedArrayType() != napi_float32_array) {
    throw Napi::Error::New(env, "_branchSetLogits: expected Float32Array");
  }
  Napi::Float32Array arr = ta.As<Napi::Float32Array>();
  std::span<const float> data(arr.Data(), arr.ElementLength());

  try {
    lloyal::branch::set_logits(handle, data, _branchStore);
  } catch (const std::exception& e) {
    throw Napi::Error::New(env, std::string("_branchSetLogits: ") + e.what());
  }

  return env.Undefined();
}

Napi::Value SessionContext::_branchPrune(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1) {
    throw Napi::Error::New(env, "_branchPrune requires (handle)");
  }

  auto handle = parseBranchHandle(info[0], "branch");
  lloyal::branch::prune(handle, _branchStore);

  return env.Undefined();
}


Napi::Value SessionContext::_branchSamplerChainReseed(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 2) {
    throw Napi::Error::New(env, "_branchSamplerChainReseed requires (handle, seed)");
  }

  auto handle = parseBranchHandle(info[0], "branch");
  auto seed = static_cast<uint32_t>(info[1].As<Napi::Number>().Uint32Value());

  // The branch owns its sampler: reseeding through it records the change, so a
  // fork taken before the reseed can no longer be fast-forwarded over it.
  try {
    lloyal::branch::reseed_sampler(handle, seed, _branchStore);
  } catch (const std::exception& e) {
    throw Napi::Error::New(env, std::string("_branchSamplerChainReseed: ") + e.what());
  }

  return env.Undefined();
}

Napi::Value SessionContext::_branchSteer(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 2) {
    throw Napi::Error::New(env, "_branchSteer requires (handle, biases[])");
  }

  auto handle = parseBranchHandle(info[0], "branch");

  if (!info[1].IsArray()) {
    throw Napi::Error::New(env, "_branchSteer: biases must be an array");
  }

  Napi::Array biasArray = info[1].As<Napi::Array>();
  uint32_t length = biasArray.Length();

  // Build vector of biases from JS [{token, bias}, ...]
  std::vector<llama_logit_bias> biases;
  biases.reserve(length);

  for (uint32_t i = 0; i < length; i++) {
    Napi::Value item = biasArray[i];
    if (!item.IsObject()) {
      throw Napi::Error::New(env, "_branchSteer: each bias must be {token, bias}");
    }
    Napi::Object obj = item.As<Napi::Object>();

    if (!obj.Has("token") || !obj.Has("bias")) {
      throw Napi::Error::New(env, "_branchSteer: each bias must have 'token' and 'bias' properties");
    }

    llama_logit_bias bias;
    bias.token = static_cast<llama_token>(obj.Get("token").As<Napi::Number>().Int32Value());
    bias.bias = obj.Get("bias").As<Napi::Number>().FloatValue();
    biases.push_back(bias);
  }

  // Create steer function that applies these biases
  // Capture by value so the vector is owned by the lambda
  lloyal::branch::set_steer(handle, [biases](llama_token_data_array& cur_p) {
    for (const auto& bias : biases) {
      for (size_t i = 0; i < cur_p.size; ++i) {
        if (cur_p.data[i].id == bias.token) {
          cur_p.data[i].logit += bias.bias;
          break;
        }
      }
    }
  }, _branchStore);

  return env.Undefined();
}

Napi::Value SessionContext::_branchClearSteer(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1) {
    throw Napi::Error::New(env, "_branchClearSteer requires (handle)");
  }

  auto handle = parseBranchHandle(info[0], "branch");

  lloyal::branch::clear_steer(handle, _branchStore);

  return env.Undefined();
}

Napi::Value SessionContext::_branchSetSamplerParams(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 2) {
    throw Napi::Error::New(env, "_branchSetSamplerParams requires (handle, params)");
  }

  auto handle = parseBranchHandle(info[0], "branch");

  LloyalSamplingParams params;
  if (info[1].IsObject()) {
    params = adaptSamplingParamsFromJS(info[1].As<Napi::Object>());
  }

  lloyal::branch::set_sampler_params(handle, params, _branchStore);

  return env.Undefined();
}

Napi::Value SessionContext::_branchSetGrammar(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 2) {
    throw Napi::Error::New(env, "_branchSetGrammar requires (handle, grammarStr)");
  }

  auto handle = parseBranchHandle(info[0], "branch");

  std::string grammar_str = info[1].As<Napi::String>().Utf8Value();

  lloyal::branch::set_grammar(
    handle,
    _model.get(),
    grammar_str.empty() ? "" : grammar_str.c_str(),
    _branchStore
  );

  return env.Undefined();
}

Napi::Value SessionContext::_branchSetGrammarOrder(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 2 || !info[1].IsBoolean()) {
    throw Napi::Error::New(env, "_branchSetGrammarOrder requires (handle, sampleFirst: boolean)");
  }

  auto handle = parseBranchHandle(info[0], "branch");
  lloyal::branch::set_grammar_order(handle, info[1].As<Napi::Boolean>().Value(), _branchStore);

  return env.Undefined();
}

Napi::Value SessionContext::_branchSetGrammarLazy(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 4) {
    throw Napi::Error::New(env, "_branchSetGrammarLazy requires (handle, grammarStr, triggerPatterns, triggerTokens)");
  }

  auto handle = parseBranchHandle(info[0], "branch");
  std::string grammar_str = info[1].As<Napi::String>().Utf8Value();

  // Extract trigger patterns (string[])
  std::vector<std::string> trigger_patterns;
  Napi::Array pArr = info[2].As<Napi::Array>();
  for (uint32_t i = 0; i < pArr.Length(); i++) {
    trigger_patterns.push_back(pArr.Get(i).As<Napi::String>().Utf8Value());
  }

  // Extract trigger tokens (number[])
  std::vector<llama_token> trigger_tokens;
  Napi::Array tArr = info[3].As<Napi::Array>();
  for (uint32_t i = 0; i < tArr.Length(); i++) {
    trigger_tokens.push_back(static_cast<llama_token>(tArr.Get(i).As<Napi::Number>().Int32Value()));
  }

  lloyal::branch::set_grammar_lazy(
    handle, _model.get(), grammar_str.c_str(),
    trigger_patterns, trigger_tokens, _branchStore
  );

  return env.Undefined();
}

// ===== BRANCH METRICS & LOGIT BIAS =====

Napi::Value SessionContext::_branchModelEntropy(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1) {
    throw Napi::TypeError::New(env, "_branchModelEntropy requires (handle[, base])");
  }

  auto handle = parseBranchHandle(info[0], "branch");

  std::string baseStr = "nats";
  if (info.Length() >= 2 && info[1].IsString()) {
    baseStr = info[1].As<Napi::String>().Utf8Value();
  }

  auto* state = _branchStore.get(handle);
  if (!state) {
    throw Napi::Error::New(env, "_branchModelEntropy: invalid handle");
  }
  if (!state->has_logits) {
    throw Napi::Error::New(env, "_branchModelEntropy: no logits captured (call prefill or commit first)");
  }

  float entropy = lloyal::metrics::model_entropy(
    state->logits_snapshot.data(), state->n_vocab, parseBase(baseStr));

  return Napi::Number::New(env, static_cast<double>(entropy));
}

Napi::Value SessionContext::_branchModelSurprisal(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 2) {
    throw Napi::TypeError::New(env, "_branchModelSurprisal requires (handle, token[, base])");
  }

  auto handle = parseBranchHandle(info[0], "branch");
  auto token = static_cast<int32_t>(info[1].As<Napi::Number>().Int32Value());

  std::string baseStr = "nats";
  if (info.Length() >= 3 && info[2].IsString()) {
    baseStr = info[2].As<Napi::String>().Utf8Value();
  }

  auto* state = _branchStore.get(handle);
  if (!state) {
    throw Napi::Error::New(env, "_branchModelSurprisal: invalid handle");
  }
  if (!state->has_logits) {
    throw Napi::Error::New(env, "_branchModelSurprisal: no logits captured (call prefill or commit first)");
  }

  float surprisal = lloyal::metrics::model_surprisal(
    state->logits_snapshot.data(), state->n_vocab, token, parseBase(baseStr));

  return Napi::Number::New(env, static_cast<double>(surprisal));
}

Napi::Value SessionContext::_branchGetSamplingPerplexity(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1) {
    throw Napi::TypeError::New(env, "_branchGetSamplingPerplexity requires (handle)");
  }

  auto handle = parseBranchHandle(info[0], "branch");
  float ppl = lloyal::branch::get_sampling_perplexity(handle, _branchStore);

  return Napi::Number::New(env, static_cast<double>(ppl));
}

Napi::Value SessionContext::_branchSetLogitBias(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 2) {
    throw Napi::TypeError::New(env, "_branchSetLogitBias requires (handle, biases[])");
  }

  auto handle = parseBranchHandle(info[0], "branch");

  if (!info[1].IsArray()) {
    throw Napi::TypeError::New(env, "_branchSetLogitBias: biases must be an array");
  }

  Napi::Array biasArray = info[1].As<Napi::Array>();
  uint32_t length = biasArray.Length();

  std::vector<llama_logit_bias> biases;
  biases.reserve(length);

  for (uint32_t i = 0; i < length; i++) {
    Napi::Value item = biasArray[i];
    if (!item.IsObject()) {
      throw Napi::Error::New(env, "_branchSetLogitBias: each bias must be {token, bias}");
    }
    Napi::Object obj = item.As<Napi::Object>();

    if (!obj.Has("token") || !obj.Has("bias")) {
      throw Napi::Error::New(env, "_branchSetLogitBias: each bias must have 'token' and 'bias' properties");
    }

    llama_logit_bias bias;
    bias.token = static_cast<llama_token>(obj.Get("token").As<Napi::Number>().Int32Value());
    bias.bias = obj.Get("bias").As<Napi::Number>().FloatValue();
    biases.push_back(bias);
  }

  lloyal::branch::set_logit_bias(handle, biases.data(), biases.size(), _branchStore);

  return env.Undefined();
}

Napi::Value SessionContext::_branchClearLogitBias(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1) {
    throw Napi::TypeError::New(env, "_branchClearLogitBias requires (handle)");
  }

  auto handle = parseBranchHandle(info[0], "branch");
  lloyal::branch::clear_logit_bias(handle, _branchStore);

  return env.Undefined();
}

// ===== STORE API =====

Napi::Value SessionContext::_storeCommit(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 2 || !info[0].IsArray() || !info[1].IsArray()) {
    throw Napi::Error::New(env, "_storeCommit requires (handles[], tokens[])");
  }

  Napi::Array jsHandles = info[0].As<Napi::Array>();
  Napi::Array jsTokens = info[1].As<Napi::Array>();
  uint32_t n = jsHandles.Length();

  if (jsTokens.Length() != n) {
    throw Napi::Error::New(env, "_storeCommit: handles and tokens must have same length");
  }

  if (n == 0) {
    auto deferred = Napi::Promise::Deferred::New(env);
    deferred.Resolve(env.Undefined());
    return deferred.Promise();
  }

  std::vector<lloyal::branch::DecodeEachItem> items(n);

  for (uint32_t i = 0; i < n; i++) {
    items[i].handle = parseBranchHandle(jsHandles.Get(i), "branch");
    items[i].token = static_cast<llama_token>(
      jsTokens.Get(i).As<Napi::Number>().Int32Value());
  }

  auto* worker = new StoreCommitWorker(env, *this, _branchStore, std::move(items));
  worker->Queue();
  return worker->GetPromise();
}

Napi::Value SessionContext::_storePrefill(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 2 || !info[0].IsArray() || !info[1].IsArray()) {
    throw Napi::Error::New(env, "_storePrefill requires (handles[], tokenArrays[][])");
  }

  Napi::Array jsHandles = info[0].As<Napi::Array>();
  Napi::Array jsTokenArrays = info[1].As<Napi::Array>();
  uint32_t n = jsHandles.Length();

  if (jsTokenArrays.Length() != n) {
    throw Napi::Error::New(env, "_storePrefill: handles and tokenArrays must have same length");
  }

  if (n == 0) {
    auto deferred = Napi::Promise::Deferred::New(env);
    deferred.Resolve(env.Undefined());
    return deferred.Promise();
  }

  std::vector<lloyal::branch::BranchHandle> handles(n);
  std::vector<std::vector<llama_token>> tokenStorage(n);

  for (uint32_t i = 0; i < n; i++) {
    handles[i] = parseBranchHandle(jsHandles.Get(i), "branch");

    Napi::Array jsArr = jsTokenArrays.Get(i).As<Napi::Array>();
    uint32_t len = jsArr.Length();
    tokenStorage[i].resize(len);
    for (uint32_t j = 0; j < len; j++) {
      tokenStorage[i][j] = static_cast<llama_token>(
        jsArr.Get(j).As<Napi::Number>().Int32Value());
    }
  }

  auto* worker = new StorePrefillWorker(env, *this, _branchStore, std::move(handles), std::move(tokenStorage));
  worker->Queue();
  return worker->GetPromise();
}

/**
 * Reports what a multimodal prefill WOULD cost, without decoding it.
 *
 * Admission needs a number before the branch is touched: `decode_segments` is
 * not atomic, so a caller that discovers the overflow midway has poisoned the
 * branch, while one that refuses up front has spent nothing. Text can be
 * measured by tokenizing it; media requires the projector's tokenization to
 * determine its row count.
 *
 * Constructing the source is the measurement: `MtmdSource` counts cells after
 * `mtmd_tokenize` and before encoder inference, so this pays media decode and
 * preprocessing. The encoder pass stays in the prefill.
 *
 * On an embedding context the input is framed with the model's own special
 * tokens, as `encodeMultimodal` places it, so the count is what that one
 * dispatch must hold.
 */
class CellsMultimodalWorker : public ContextWorker {
public:
  CellsMultimodalWorker(Napi::Env env, SessionContext& owner,
                        mtmd_context* mtmd,
                        int32_t nEmbdInp,
                        std::vector<llama_token> sep,
                        std::string prompt,
                        OwnedMedia media,
                        bool addSpecial)
    : ContextWorker(env, owner), _deferred(env), _mtmd(mtmd), _nEmbdInp(nEmbdInp),
      _sep(std::move(sep)), _prompt(std::move(prompt)),
      _media(std::move(media)), _addSpecial(addSpecial) {}

  void Execute() override {
    try {
      if (!_media.error.empty()) throw std::runtime_error(_media.error);
      const auto inputs = _media.views();
      lloyal::MtmdSource source(
          _mtmd, _prompt, inputs,
          std::span<const llama_token>(_sep), _nEmbdInp, _media.limits, _addSpecial);
      _cells = static_cast<int64_t>(source.cells());
    } catch (const std::exception& e) { SetError(e.what()); }
  }

  void OnOK() override {
    _deferred.Resolve(Napi::Number::New(Env(), static_cast<double>(_cells)));
  }
  void OnError(const Napi::Error& err) override { _deferred.Reject(err.Value()); }
  Napi::Promise GetPromise() { return _deferred.Promise(); }

private:
  Napi::Promise::Deferred _deferred;
  mtmd_context* _mtmd;
  int32_t _nEmbdInp;
  std::vector<llama_token> _sep;
  std::string _prompt;
  OwnedMedia _media;
  bool _addSpecial;
  int64_t _cells = 0;
};

/**
 * AsyncWorker for embedding a multimodal input: a marshaller, like its
 * siblings. `lloyal::MtmdSource`, built with the model's own special tokens,
 * produces the segment stream; `embedding::encode` places it whole and
 * refuses, before anything runs, a stream larger than one dispatch.
 */
class EncodeMultimodalWorker : public ContextWorker {
public:
  EncodeMultimodalWorker(Napi::Env env, SessionContext& owner,
                         llama_context* ctx,
                         mtmd_context* mtmd,
                         int32_t nEmbdInp,
                         std::string prompt,
                         OwnedMedia media,
                         bool addSpecial)
    : ContextWorker(env, owner), _deferred(env), _ctx(ctx), _mtmd(mtmd),
      _nEmbdInp(nEmbdInp), _prompt(std::move(prompt)), _media(std::move(media)),
      _addSpecial(addSpecial) {}

  void Execute() override {
    try {
      if (!_media.error.empty()) throw std::runtime_error(_media.error);
      const auto inputs = _media.views();
      lloyal::MtmdSource source(
          _mtmd, _prompt, inputs, {}, _nEmbdInp, _media.limits, _addSpecial);
      lloyal::embedding::encode(_ctx, source);
    } catch (const std::exception& e) { SetError(e.what()); }
  }

  void OnOK() override { _deferred.Resolve(Env().Undefined()); }
  void OnError(const Napi::Error& err) override { _deferred.Reject(err.Value()); }
  Napi::Promise GetPromise() { return _deferred.Promise(); }

private:
  Napi::Promise::Deferred _deferred;
  llama_context* _ctx;
  mtmd_context* _mtmd;
  int32_t _nEmbdInp;
  std::string _prompt;
  OwnedMedia _media;
  bool _addSpecial;
};

Napi::Value SessionContext::_storePrefillMultimodal(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (!_mtmdContext) {
    throw Napi::Error::New(env,
      "_storePrefillMultimodal requires a multimodal context — pass mmprojPath to createContext");
  }
  if (info.Length() < 4 || !info[0].IsArray() || !info[1].IsArray() ||
      !info[2].IsArray() || !info[3].IsArray()) {
    throw Napi::Error::New(env,
      "_storePrefillMultimodal requires (handles[], sepTokens[][], prompts[], inputs[][], audioLimits?[])");
  }

  Napi::Array jsHandles = info[0].As<Napi::Array>();
  Napi::Array jsSeps = info[1].As<Napi::Array>();
  Napi::Array jsPrompts = info[2].As<Napi::Array>();
  Napi::Array jsInputs = info[3].As<Napi::Array>();
  const uint32_t n = jsHandles.Length();

  if (jsSeps.Length() != n || jsPrompts.Length() != n || jsInputs.Length() != n) {
    throw Napi::Error::New(env,
      "_storePrefillMultimodal: all argument arrays must have the same length");
  }
  if (info.Length() > 4 && !info[4].IsUndefined() &&
      (!info[4].IsArray() || info[4].As<Napi::Array>().Length() != n)) {
    throw Napi::TypeError::New(env, "audio limits must have one entry per branch");
  }
  if (n == 0) {
    auto deferred = Napi::Promise::Deferred::New(env);
    deferred.Resolve(Napi::Array::New(env, 0));
    return deferred.Promise();
  }

  // Marshal everything on the JS thread — the worker owns copies (Buffers
  // must never be touched off-thread).
  std::vector<lloyal::branch::BranchHandle> handles(n);
  std::vector<std::vector<llama_token>> sepStorage(n);
  std::vector<std::string> prompts(n);
  std::vector<OwnedMedia> media(n);

  for (uint32_t i = 0; i < n; i++) {
    handles[i] = parseBranchHandle(jsHandles.Get(i), "branch");

    Napi::Array jsSep = jsSeps.Get(i).As<Napi::Array>();
    sepStorage[i].resize(jsSep.Length());
    for (uint32_t j = 0; j < jsSep.Length(); j++) {
      sepStorage[i][j] = static_cast<llama_token>(
        jsSep.Get(j).As<Napi::Number>().Int32Value());
    }

    prompts[i] = jsPrompts.Get(i).As<Napi::String>().Utf8Value();

    const auto budget = info.Length() > 4 && info[4].IsArray()
        ? info[4].As<Napi::Array>().Get(i) : env.Undefined();
    media[i] = copyMedia(jsInputs.Get(i).As<Napi::Array>(), budget);
  }

  // A handle may appear at most once per call — the kernel's rule, applied
  // to the marshaled handles: this path dispatches one branch at a time, so
  // decode_scatter never sees the pair, and the values checked are exactly
  // the values dispatched.
  try {
    lloyal::branch::require_distinct_handles(handles, "_storePrefillMultimodal");
  } catch (const std::exception& e) {
    throw Napi::Error::New(env, e.what());
  }

  const int32_t nEmbdInp = llama_model_n_embd_inp(_model.get());

  auto* worker = new StorePrefillMultimodalWorker(
      env, *this, _branchStore, _mtmdContext, nEmbdInp,
      std::move(handles), std::move(sepStorage), std::move(prompts),
      std::move(media));
  worker->Queue();
  return worker->GetPromise();
}

Napi::Value SessionContext::_cellsMultimodal(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (!_mtmdContext) {
    throw Napi::Error::New(env,
      "_cellsMultimodal requires a multimodal context — pass mmprojPath to createContext");
  }
  if (info.Length() < 3 || !info[0].IsArray() || !info[1].IsString() || !info[2].IsArray()) {
    throw Napi::Error::New(env,
      "_cellsMultimodal requires (sepTokens[], prompt, inputs[], audioLimits?)");
  }

  // One delta at a time: admission is a per-delta question, and SETTLE already
  // walks its items in order deducting from a running headroom.
  Napi::Array jsSep = info[0].As<Napi::Array>();
  std::vector<llama_token> sep(jsSep.Length());
  for (uint32_t i = 0; i < jsSep.Length(); i++) {
    sep[i] = static_cast<llama_token>(jsSep.Get(i).As<Napi::Number>().Int32Value());
  }

  std::string prompt = info[1].As<Napi::String>().Utf8Value();

  auto media = copyMedia(info[2].As<Napi::Array>(),
      info.Length() > 3 ? info[3] : env.Undefined());

  const int32_t nEmbdInp = llama_model_n_embd_inp(_model.get());

  auto* worker = new CellsMultimodalWorker(
      env, *this, _mtmdContext, nEmbdInp,
      std::move(sep), std::move(prompt), std::move(media), _embeddings);
  worker->Queue();
  return worker->GetPromise();
}

Napi::Value SessionContext::encodeMultimodal(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (!_embeddings || !_mtmdContext) {
    throw Napi::Error::New(env,
      "encodeMultimodal requires an embedding context with a projector; pass embeddings: true and mmprojPath to createContext");
  }
  if (info.Length() < 2 || !info[0].IsString() || !info[1].IsArray()) {
    throw Napi::TypeError::New(env, "encodeMultimodal requires (prompt, inputs[], audioLimits?)");
  }

  auto media = copyMedia(info[1].As<Napi::Array>(),
      info.Length() > 2 ? info[2] : env.Undefined());

  auto* worker = new EncodeMultimodalWorker(
      env, *this, _context, _mtmdContext, llama_model_n_embd_inp(_model.get()),
      info[0].As<Napi::String>().Utf8Value(), std::move(media), _embeddings);
  worker->Queue();
  return worker->GetPromise();
}

Napi::Value SessionContext::supportsVision(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();
  return Napi::Boolean::New(env,
    _mtmdContext != nullptr && mtmd_support_vision(_mtmdContext));
}

Napi::Value SessionContext::supportsAudio(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();
  return Napi::Boolean::New(env,
    _mtmdContext != nullptr && mtmd_support_audio(_mtmdContext));
}

Napi::Value SessionContext::audioSampleRate(const Napi::CallbackInfo& info) {
  ensureNotDisposed();
  return Napi::Number::New(info.Env(),
      _mtmdContext && mtmd_support_audio(_mtmdContext)
          ? mtmd_get_audio_sample_rate(_mtmdContext) : 0);
}

Napi::Value SessionContext::_storeMergeLogits(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 3 || !info[1].IsArray() || !info[2].IsNumber()) {
    throw Napi::Error::New(env, "_storeMergeLogits requires (dstHandle, srcHandles[], alpha)");
  }

  auto dstHandle = parseBranchHandle(info[0], "branch");

  Napi::Array jsSrcs = info[1].As<Napi::Array>();
  uint32_t n = jsSrcs.Length();

  std::vector<lloyal::branch::BranchHandle> srcHandles(n);
  for (uint32_t i = 0; i < n; i++) {
    srcHandles[i] = parseBranchHandle(jsSrcs.Get(i), "branch");
  }

  float alpha = static_cast<float>(info[2].As<Napi::Number>().DoubleValue());

  try {
    _branchStore.merge_logits(
        dstHandle,
        std::span<const lloyal::branch::BranchHandle>(srcHandles.data(), srcHandles.size()),
        alpha);
  } catch (const std::exception& e) {
    throw Napi::Error::New(env, std::string("_storeMergeLogits: ") + e.what());
  }

  return env.Undefined();
}

Napi::Value SessionContext::_branchFastForward(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 2) {
    throw Napi::Error::New(env, "_branchFastForward requires (parent, child)");
  }

  auto parent = parseBranchHandle(info[0], "branch");
  auto child = parseBranchHandle(info[1], "branch");
  try {
    lloyal::branch::fast_forward(parent, child, _branchStore);
  } catch (const std::exception& e) {
    throw Napi::Error::New(env, std::string("_branchFastForward: ") + e.what());
  }

  return env.Undefined();
}

Napi::Value SessionContext::_branchEvict(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 3) {
    throw Napi::Error::New(env, "_branchEvict requires (handle, p0, p1)");
  }

  auto handle = parseBranchHandle(info[0], "_branchEvict");
  auto p0 = parsePosition(info[1], "_branchEvict");
  auto p1 = parsePosition(info[2], "_branchEvict");
  try {
    _branchStore.evict(handle, p0, p1);
  } catch (const std::exception& e) {
    throw Napi::Error::New(env, std::string("_branchEvict: ") + e.what());
  }

  return env.Undefined();
}

Napi::Value SessionContext::_branchRevision(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1) {
    throw Napi::Error::New(env, "_branchRevision requires (handle)");
  }

  auto handle = parseBranchHandle(info[0], "_branchRevision");
  return Napi::Number::New(env, static_cast<double>(_branchStore.revision(handle)));
}

Napi::Value SessionContext::_branchLedger(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1) {
    throw Napi::Error::New(env, "_branchLedger requires (handle)");
  }

  auto handle = parseBranchHandle(info[0], "_branchLedger");
  const auto records = _branchStore.ledger(handle);
  Napi::Array result = Napi::Array::New(env, records.size());
  for (size_t i = 0; i < records.size(); ++i) {
    const auto& rec = records[i];
    Napi::Object obj = Napi::Object::New(env);
    const char* kind = nullptr;
    switch (rec.kind) {
      case lloyal::branch::LedgerRecord::Kind::Media: kind = "media"; break;
      case lloyal::branch::LedgerRecord::Kind::Evicted: kind = "evicted"; break;
      default:
        throw Napi::Error::New(env, "_branchLedger: unknown ledger record kind");
    }
    obj.Set("kind", Napi::String::New(env, kind));
    obj.Set("p0", Napi::Number::New(env, static_cast<double>(rec.p0)));
    obj.Set("p1", Napi::Number::New(env, static_cast<double>(rec.p1)));
    Napi::Array runs = Napi::Array::New(env, rec.runs.size());
    for (size_t j = 0; j < rec.runs.size(); ++j) {
      Napi::Object run = Napi::Object::New(env);
      run.Set("position", Napi::Number::New(env, static_cast<double>(rec.runs[j].position)));
      run.Set("cells", Napi::Number::New(env, static_cast<double>(rec.runs[j].cells)));
      runs.Set(static_cast<uint32_t>(j), run);
    }
    obj.Set("runs", runs);
    result.Set(static_cast<uint32_t>(i), obj);
  }
  return result;
}

Napi::Value SessionContext::_branchPruneSubtree(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1) {
    throw Napi::Error::New(env, "_branchPruneSubtree requires (handle)");
  }

  auto handle = parseBranchHandle(info[0], "branch");
  lloyal::branch::pruneSubtree(handle, _branchStore);

  return env.Undefined();
}

Napi::Value SessionContext::_branchParent(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1) {
    throw Napi::Error::New(env, "_branchParent requires (handle)");
  }

  auto handle = parseBranchHandle(info[0], "branch");
  auto parent = _branchStore.parent(handle);

  return Napi::Number::New(env, parent);
}

Napi::Value SessionContext::_branchForkHead(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1) {
    throw Napi::Error::New(env, "_branchForkHead requires (handle)");
  }

  auto handle = parseBranchHandle(info[0], "branch");
  auto fh = lloyal::branch::get_fork_head(handle, _branchStore);

  return Napi::Number::New(env, fh);
}

Napi::Value SessionContext::_branchChildren(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1) {
    throw Napi::Error::New(env, "_branchChildren requires (handle)");
  }

  auto handle = parseBranchHandle(info[0], "branch");
  const auto& children = _branchStore.children(handle);

  Napi::Array result = Napi::Array::New(env, children.size());
  for (size_t i = 0; i < children.size(); i++) {
    result.Set(static_cast<uint32_t>(i), Napi::Number::New(env, children[i]));
  }

  return result;
}

Napi::Value SessionContext::_branchIsLeaf(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1) {
    throw Napi::Error::New(env, "_branchIsLeaf requires (handle)");
  }

  auto handle = parseBranchHandle(info[0], "branch");

  return Napi::Boolean::New(env, _branchStore.isLeaf(handle));
}

Napi::Value SessionContext::_branchIsActive(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1) {
    throw Napi::Error::New(env, "_branchIsActive requires (handle)");
  }

  auto handle = parseBranchHandle(info[0], "branch");

  return Napi::Boolean::New(env, _branchStore.isActive(handle));
}

Napi::Value SessionContext::_storeRetainOnly(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  if (info.Length() < 1) {
    throw Napi::Error::New(env, "_storeRetainOnly requires (handle)");
  }

  auto handle = parseBranchHandle(info[0], "branch");
  _branchStore.retainOnly(handle);

  return env.Undefined();
}

Napi::Value SessionContext::_storeAvailable(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  return Napi::Number::New(env, static_cast<double>(_branchStore.available()));
}

Napi::Value SessionContext::_storeKvPressure(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ensureNotDisposed();

  auto p = _branchStore.kv_pressure();
  auto obj = Napi::Object::New(env);
  obj.Set("nCtx", Napi::Number::New(env, static_cast<double>(p.n_ctx)));
  obj.Set("cellsUsed", Napi::Number::New(env, static_cast<double>(p.cells_used)));
  obj.Set("remaining", Napi::Number::New(env, static_cast<double>(p.remaining)));
  return obj;
}

} // namespace liblloyal_node
