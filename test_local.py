import torch
import matplotlib.pyplot as plt
from transformer_lens import HookedTransformer

# ==========================================
# 1. SETUP & MODEL LOADING
# ==========================================
print("1. Loading Model...")
# We use 'gpt2-small' for the plumbing test because it's fast.
# In the real run, you will change this string to 'deepseek-ai/DeepSeek-R1-Distill-Llama-8B'
model = HookedTransformer.from_pretrained("gpt2-small", device="cpu")
model.eval() # Disable dropout for deterministic results

# ==========================================
# 2. DEFINE THE TASK (Association)
# ==========================================
# We use a prompt GPT-2 can actually solve.
prompt = "The capital of France is"
target_word = " Paris" # Note the space! Tokenizers often include leading spaces.

# Convert target word to its Token ID (Integer)
target_token_id = model.to_single_token(target_word)
print(f"2. Task: Predict '{target_word}' (ID: {target_token_id}) given '{prompt}'")

# ==========================================
# 3. RUN WITH CACHE
# ==========================================
# This runs the model and saves all internal states (activations) to 'cache'
print("3. Running Forward Pass...")
logits, cache = model.run_with_cache(prompt)

# ==========================================
# 4. PLUMBING CHECK A: LAYER-WISE LENS
#    (Does the answer emerge as we go up the layers?)
# ==========================================
print("4. Running Layer-Lens Check...")

layer_probs = []
n_layers = model.cfg.n_layers

# We look at the residual stream at the FINAL token position (-1) for every layer
for layer in range(n_layers):
    # Hook name for the end of a residual block
    hook_name = f"blocks.{layer}.hook_resid_post"
    
    # Get the residual state: shape [batch, pos, d_model]
    resid = cache[hook_name]
    
    # We only care about the LAST token position (where it predicts 'Paris')
    final_token_resid = resid[0, -1, :] 
    
    # Apply the "Logit Lens": Multiply by the Unembedding Matrix (W_U)
    # This asks: "If we stopped right now, what would you say?"
    normalized_resid = model.ln_final(final_token_resid)
    layer_logits = normalized_resid @ model.W_U
    
    # Convert to probability
    layer_prob = torch.softmax(layer_logits, dim=-1)
    
    # Grab the probability of " Paris"
    target_prob = layer_prob[target_token_id].item()
    layer_probs.append(target_prob)

# ==========================================
# 5. PLUMBING CHECK B: THE SEISMOGRAPH (TIME-WISE)
#    (Does the final layer know the answer earlier in the sentence?)
# ==========================================
print("5. Running Seismograph Check...")

# This is what your Project is actually about: Checking over TIME (Tokens), not Layers.
# We look at the FINAL layer's output at every token position.
final_logits = logits[0] # Shape: [seq_len, vocab_size]
token_probs = []

tokens_str = model.to_str_tokens(prompt)

for pos, token in enumerate(tokens_str):
    # Get prob distribution at this position
    pos_prob = torch.softmax(final_logits[pos], dim=-1)
    
    # Track the prob of " Paris"
    p = pos_prob[target_token_id].item()
    token_probs.append(p)

# ==========================================
# 6. VISUALIZATION (Matplotlib)
# ==========================================
print("6. Generating Plots...")

fig, ax = plt.subplots(1, 2, figsize=(12, 5))

# Plot A: Layer-Wise (Depth)
ax[0].plot(range(n_layers), layer_probs, marker='o', color='blue')
ax[0].set_title(f"Layer-Wise Logit Lens\n(Prompt: '{prompt}')")
ax[0].set_xlabel("Layer Index")
ax[0].set_ylabel(f"Prob of '{target_word}'")
ax[0].grid(True)

# Plot B: Seismograph (Time)
ax[1].plot(range(len(tokens_str)), token_probs, marker='x', color='red', linestyle='--')
ax[1].set_xticks(range(len(tokens_str)))
ax[1].set_xticklabels(tokens_str, rotation=45)
ax[1].set_title(f"Seismograph (Time)\n(Tracking '{target_word}' over context)")
ax[1].set_xlabel("Token Position")
ax[1].set_ylabel("Probability")
ax[1].grid(True)

plt.tight_layout()
plt.savefig("pipeline_test.png")
print("SUCCESS: Graph saved to 'pipeline_test.png'")