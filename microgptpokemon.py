"""
MicroGPT + LoRA: Pokémon Name Classifier
=========================================
Extends Karpathy's MicroGPT with:
  1. LoRA (Low-Rank Adaptation) on attention Q and V projections
  2. A classification head (binary: Pokémon vs not-Pokémon)
  3. Training on Pokémon names (positive) + real human names (negative)
  4. Inference: input a name, get confidence score

Architecture:
  - Base: same Value-based autograd, same GPT architecture
  - LoRA: rank-r decomposition matrices added to attn_wq and attn_wv
  - Classification: uses final token's hidden state → 2-class sigmoid output
"""

import os
import math
import random
random.seed(42)

# =============================================================================
# DATASETS
# =============================================================================

# Pokémon names from Generations I-V (positive examples)
POKEMON_NAMES = [
    # Gen I (Kanto) - 151
    "bulbasaur", "ivysaur", "venusaur", "charmander", "charmeleon", "charizard",
    "squirtle", "wartortle", "blastoise", "caterpie", "metapod", "butterfree",
    "weedle", "kakuna", "beedrill", "pidgey", "pidgeotto", "pidgeot",
    "rattata", "raticate", "spearow", "fearow", "ekans", "arbok",
    "pikachu", "raichu", "sandshrew", "sandslash", "nidorina", "nidoqueen",
    "nidorino", "nidoking", "clefairy", "clefable", "vulpix", "ninetales",
    "jigglypuff", "wigglytuff", "zubat", "golbat", "oddish", "gloom",
    "vileplume", "paras", "parasect", "venonat", "venomoth", "diglett",
    "dugtrio", "meowth", "persian", "psyduck", "golduck", "mankey",
    "primeape", "growlithe", "arcanine", "poliwag", "poliwhirl", "poliwrath",
    "abra", "kadabra", "alakazam", "machop", "machoke", "machamp",
    "bellsprout", "weepinbell", "victreebel", "tentacool", "tentacruel",
    "geodude", "graveler", "golem", "ponyta", "rapidash", "slowpoke",
    "slowbro", "magnemite", "magneton", "doduo", "dodrio", "seel",
    "dewgong", "grimer", "muk", "shellder", "cloyster", "gastly",
    "haunter", "gengar", "onix", "drowzee", "hypno", "krabby",
    "kingler", "voltorb", "electrode", "exeggcute", "exeggutor", "cubone",
    "marowak", "hitmonlee", "hitmonchan", "lickitung", "koffing", "weezing",
    "rhyhorn", "rhydon", "chansey", "tangela", "kangaskhan", "horsea",
    "seadra", "goldeen", "seaking", "staryu", "starmie", "scyther",
    "jynx", "electabuzz", "magmar", "pinsir", "tauros", "magikarp",
    "gyarados", "lapras", "ditto", "eevee", "vaporeon", "jolteon",
    "flareon", "porygon", "omanyte", "omastar", "kabuto", "kabutops",
    "aerodactyl", "snorlax", "articuno", "zapdos", "moltres", "dratini",
    "dragonair", "dragonite", "mewtwo", "mew",
    # Gen II (Johto) - selected
    "chikorita", "bayleef", "meganium", "cyndaquil", "quilava", "typhlosion",
    "totodile", "croconaw", "feraligatr", "sentret", "furret", "hoothoot",
    "noctowl", "ledyba", "ledian", "spinarak", "ariados", "crobat",
    "chinchou", "lanturn", "pichu", "togepi", "togetic", "mareep",
    "flaaffy", "ampharos", "bellossom", "marill", "azumarill", "sudowoodo",
    "espeon", "umbreon", "murkrow", "slowking", "misdreavus", "unown",
    "wobbuffet", "girafarig", "pineco", "forretress", "dunsparce", "gligar",
    "steelix", "snubbull", "granbull", "scizor", "shuckle", "heracross",
    "sneasel", "teddiursa", "ursaring", "slugma", "magcargo", "swinub",
    "piloswine", "corsola", "remoraid", "octillery", "delibird", "mantine",
    "skarmory", "houndour", "houndoom", "kingdra", "phanpy", "donphan",
    "stantler", "smeargle", "tyrogue", "hitmontop", "smoochum", "elekid",
    "magby", "miltank", "blissey", "raikou", "entei", "suicune",
    "larvitar", "pupitar", "tyranitar", "lugia", "celebi",
    # Gen III (Hoenn) - selected
    "treecko", "grovyle", "sceptile", "torchic", "combusken", "blaziken",
    "mudkip", "marshtomp", "swampert", "poochyena", "mightyena", "zigzagoon",
    "linoone", "wurmple", "beautifly", "dustox", "lotad", "lombre",
    "ludicolo", "seedot", "nuzleaf", "shiftry", "taillow", "swellow",
    "wingull", "pelipper", "ralts", "kirlia", "gardevoir", "surskit",
    "shroomish", "breloom", "slakoth", "vigoroth", "slaking", "nincada",
    "ninjask", "shedinja", "whismur", "loudred", "exploud", "makuhita",
    "hariyama", "nosepass", "skitty", "delcatty", "sableye", "mawile",
    "aron", "lairon", "aggron", "meditite", "medicham", "electrike",
    "manectric", "plusle", "minun", "volbeat", "illumise", "roselia",
    "gulpin", "swalot", "carvanha", "sharpedo", "wailmer", "wailord",
    "numel", "camerupt", "torkoal", "spoink", "grumpig", "spinda",
    "trapinch", "vibrava", "flygon", "cacnea", "cacturne", "swablu",
    "altaria", "zangoose", "seviper", "lunatone", "solrock", "barboach",
    "whiscash", "corphish", "crawdaunt", "baltoy", "claydol", "lileep",
    "cradily", "anorith", "armaldo", "feebas", "milotic", "castform",
    "kecleon", "shuppet", "banette", "duskull", "dusclops", "tropius",
    "chimecho", "absol", "snorunt", "glalie", "spheal", "sealeo",
    "walrein", "clamperl", "huntail", "gorebyss", "relicanth", "luvdisc",
    "bagon", "shelgon", "salamence", "beldum", "metang", "metagross",
    "regirock", "regice", "registeel", "latias", "latios", "kyogre",
    "groudon", "rayquaza", "jirachi", "deoxys",
]

# Real human names (negative examples) - hardcoded subset for portability
# In practice you'd load from names.txt, but this avoids download dependencies
HUMAN_NAMES = [
    "emma", "olivia", "ava", "isabella", "sophia", "mia", "charlotte", "amelia",
    "harper", "evelyn", "abigail", "emily", "elizabeth", "sofia", "avery",
    "ella", "scarlett", "grace", "victoria", "riley", "aria", "lily", "aurora",
    "zoey", "nora", "camila", "hannah", "savannah", "addison", "brooklyn",
    "lucy", "stella", "natalie", "zoe", "leah", "hazel", "violet", "aurora",
    "penelope", "eleanor", "naomi", "alice", "ruby", "eva", "serenity",
    "autumn", "adeline", "hailey", "gianna", "valentina", "isla", "eliana",
    "quinn", "nevaeh", "ivy", "sadie", "piper", "lydia", "alexa", "josephine",
    "liam", "noah", "oliver", "james", "benjamin", "lucas", "henry", "alexander",
    "mason", "michael", "ethan", "daniel", "jacob", "logan", "jackson",
    "sebastian", "jack", "aiden", "owen", "samuel", "ryan", "nathan",
    "wyatt", "matthew", "luke", "david", "joseph", "carter", "andrew",
    "julian", "gabriel", "anthony", "dylan", "lincoln", "thomas", "john",
    "charles", "christopher", "jaxon", "maverick", "josiah", "isaiah",
    "adrian", "christian", "joshua", "ezra", "colton", "connor", "robert",
    "william", "sarah", "jennifer", "jessica", "ashley", "amanda", "stephanie",
    "melissa", "nicole", "michelle", "kimberly", "brittany", "christina",
    "rachel", "tiffany", "heather", "megan", "courtney", "katherine",
    "laura", "kelsey", "andrea", "crystal", "maria", "rebecca", "allison",
    "sandra", "patricia", "donna", "carol", "diane", "nancy", "betty",
    "helen", "dorothy", "margaret", "ruth", "virginia", "deborah", "karen",
    "sharon", "pamela", "brenda", "cynthia", "kathleen", "carolyn", "janice",
    "peter", "richard", "george", "kenneth", "edward", "brian", "ronald",
    "timothy", "jason", "jeffrey", "frank", "scott", "eric", "stephen",
    "raymond", "gregory", "kevin", "jose", "dennis", "larry", "jerry",
    "alexander", "patrick", "raymond", "eugene", "russell", "bobby", "howard",
    "carlos", "juan", "bruce", "randy", "albert", "willie", "vincent",
    "philip", "ralph", "roy", "louis", "eugene", "wayne", "alan", "gerald",
    "roger", "harry", "carl", "arthur", "lawrence", "terry", "sean",
    "austin", "jesse", "bryan", "billy", "bruce", "jordan", "albert",
    "dylan", "ralph", "gabriel", "joe", "logan", "alan", "juan", "wayne",
    "elijah", "randy", "albert", "harold", "eugene", "russell", "bobby",
    "martin", "leonard", "theodore", "francis", "cecil", "clifford", "edgar",
    "claude", "chester", "herbert", "ernest", "horace", "vernon", "lester",
    "cornelius", "beauregard", "bartholomew", "montgomery", "reginald",
    "archibald", "frederick", "sigmund", "percival", "leopold", "bernard",
    "gertrude", "mildred", "bernice", "gladys", "florence", "beatrice",
    "constance", "josephine", "winifred", "henrietta", "millicent", "prudence",
    "priscilla", "rosalind", "genevieve", "evangeline", "clementine",
    "guadalupe", "magdalena", "esperanza", "alejandro", "francisco", "miguel",
    "fernando", "roberto", "ricardo", "eduardo", "santiago", "antonio",
    "giuseppe", "giovanni", "alessandro", "francesco", "lorenzo", "matteo",
    "nikolai", "dmitri", "aleksei", "vladimir", "mikhail", "sergei",
    "hiroshi", "takeshi", "makoto", "kenji", "yuki", "haruki", "akira",
    "wei", "ming", "chen", "li", "zhang", "wang", "liu", "yang",
    "priya", "ananya", "deepak", "rahul", "suresh", "vikram", "pooja",
    "fatima", "mohammed", "omar", "hassan", "yusuf", "aisha", "leila",
]
random.shuffle(HUMAN_NAMES)

# Remove any human names that happen to also be pokemon names
pokemon_set = set(POKEMON_NAMES)
HUMAN_NAMES = [n for n in HUMAN_NAMES if n not in pokemon_set]

print(f"Pokémon names: {len(POKEMON_NAMES)}")
print(f"Human names:   {len(HUMAN_NAMES)}")

# Build vocabulary from ALL names (both pokemon + human)
all_names = POKEMON_NAMES + HUMAN_NAMES
uchars = sorted(set(''.join(all_names)))
BOS = len(uchars)
vocab_size = len(uchars) + 1
print(f"Unique chars:  {uchars}")
print(f"Vocab size:    {vocab_size}")

# =============================================================================
# AUTOGRAD ENGINE (same as microgpt)
# =============================================================================


class Value:
    __slots__ = ('data', 'grad', '_children', '_local_grads')

    def __init__(self, data, children=(), local_grads=()):
        self.data = data
        self.grad = 0
        self._children = children
        self._local_grads = local_grads

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, (self, other), (1, 1))

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    def __pow__(self, other): return Value(self.data**other,
                                           (self,), (other * self.data**(other-1),))

    def log(self): return Value(math.log(self.data + 1e-10),
                                (self,), (1/(self.data + 1e-10),))

    def exp(self): return Value(math.exp(max(-20, min(20, self.data))),
                                (self,), (math.exp(max(-20, min(20, self.data))),))

    def relu(self): return Value(max(0, self.data),
                                 (self,), (float(self.data > 0),))

    def sigmoid(self):
        s = 1 / (1 + math.exp(-max(-20, min(20, self.data))))
        return Value(s, (self,), (s * (1 - s),))

    def __neg__(self): return self * -1
    def __radd__(self, other): return self + other
    def __sub__(self, other): return self + (-other)
    def __rsub__(self, other): return other + (-self)
    def __rmul__(self, other): return self * other
    def __truediv__(self, other): return self * other**-1
    def __rtruediv__(self, other): return other * self**-1

    def backward(self):
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._children:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        self.grad = 1
        for v in reversed(topo):
            for child, local_grad in zip(v._children, v._local_grads):
                child.grad += local_grad * v.grad

# =============================================================================
# MODEL PARAMETERS
# =============================================================================


n_embd = 16      # embedding dimension (keep small for speed)
n_head = 4       # number of attention heads
# 1 layer to keep training fast (pure python autograd is slow!)
n_layer = 1
block_size = 20   # max name length + BOS tokens
head_dim = n_embd // n_head
lora_rank = 4    # LoRA rank: small rank for parameter-efficient adaptation

# Helper: create a weight matrix of Value objects


def matrix(nout, nin, std=0.08): return [
    [Value(random.gauss(0, std)) for _ in range(nin)] for _ in range(nout)]


# --- Base GPT weights ---
state_dict = {
    'wte': matrix(vocab_size, n_embd),
    'wpe': matrix(block_size, n_embd),
}
for i in range(n_layer):
    state_dict[f'layer{i}.attn_wq'] = matrix(n_embd, n_embd)
    state_dict[f'layer{i}.attn_wk'] = matrix(n_embd, n_embd)
    state_dict[f'layer{i}.attn_wv'] = matrix(n_embd, n_embd)
    state_dict[f'layer{i}.attn_wo'] = matrix(n_embd, n_embd)
    state_dict[f'layer{i}.mlp_fc1'] = matrix(4 * n_embd, n_embd)
    state_dict[f'layer{i}.mlp_fc2'] = matrix(n_embd, 4 * n_embd)

# --- LoRA weights (added to Q and V projections) ---
# LoRA decomposes the weight update as: delta_W = A @ B
# A is (n_embd x lora_rank), B is (lora_rank x n_embd)
# This means instead of updating all n_embd^2 params, we only train 2 * n_embd * lora_rank params
for i in range(n_layer):
    state_dict[f'layer{i}.lora_q_A'] = matrix(
        n_embd, lora_rank, std=0.08)  # down-project
    state_dict[f'layer{i}.lora_q_B'] = matrix(
        lora_rank, n_embd, std=0.01)  # up-project (init small)
    state_dict[f'layer{i}.lora_v_A'] = matrix(n_embd, lora_rank, std=0.08)
    state_dict[f'layer{i}.lora_v_B'] = matrix(lora_rank, n_embd, std=0.01)

# --- Classification head ---
# Takes the final hidden state (n_embd dims) and projects to 1 logit (binary classification)
state_dict['cls_head'] = matrix(1, n_embd, std=0.02)

# Collect all params for the optimizer
params = [p for mat in state_dict.values() for row in mat for p in row]
print(f"Total params:  {len(params)}")

# Count LoRA + classification head params separately
lora_param_count = sum(
    len(row) * len(state_dict[k])
    for k in state_dict if 'lora' in k or 'cls' in k
    for row in [state_dict[k][0]]  # just to get dimensions
)
print(
    f"LoRA + cls params: {n_layer * 4 * n_embd * lora_rank + n_embd} (the rest are base GPT params)")

# =============================================================================
# MODEL ARCHITECTURE
# =============================================================================


def linear(x, w):
    """Matrix-vector multiply: y = W @ x"""
    return [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w]


def linear_with_lora(x, w, lora_A, lora_B):
    """
    Linear layer with LoRA: y = W @ x + A @ (B @ x)

    The base weight W gives the pretrained transformation.
    The LoRA term A @ B @ x is a low-rank correction that adapts the layer.
    A is (n_embd x lora_rank), B is (lora_rank x n_embd):
      - B @ x projects x down to lora_rank dimensions
      - A @ (B @ x) projects back up to n_embd dimensions
    This is much cheaper than a full n_embd x n_embd update.
    """
    base_out = linear(x, w)                  # W @ x  (base transformation)
    lora_hidden = linear(x, lora_B)          # B @ x  (project down to rank)
    lora_out = linear(lora_hidden, lora_A)   # A @ (B @ x) (project back up)
    return [b + l for b, l in zip(base_out, lora_out)]  # combine


def softmax(logits):
    max_val = max(val.data for val in logits)
    exps = [(val - max_val).exp() for val in logits]
    total = sum(exps)
    return [e / total for e in exps]


def rmsnorm(x):
    ms = sum(xi * xi for xi in x) / len(x)
    scale = (ms + 1e-5) ** -0.5
    return [xi * scale for xi in x]


def gpt_encode(token_ids):
    """
    Run the full GPT encoder over a token sequence.
    Returns the hidden state at the LAST position (used for classification).

    Unlike the original microgpt which processes one token at a time for generation,
    here we process all tokens and only care about the final representation.
    """
    keys = [[] for _ in range(n_layer)]
    values = [[] for _ in range(n_layer)]
    last_hidden = None

    for pos_id, token_id in enumerate(token_ids):
        if pos_id >= block_size:
            break

        # Embed: token + position
        tok_emb = state_dict['wte'][token_id]
        pos_emb = state_dict['wpe'][pos_id]
        x = [t + p for t, p in zip(tok_emb, pos_emb)]
        x = rmsnorm(x)

        for li in range(n_layer):
            # --- Multi-head attention with LoRA on Q and V ---
            x_residual = x
            x = rmsnorm(x)

            # Q uses LoRA: q = (W_q + A_q @ B_q) @ x
            q = linear_with_lora(
                x,
                state_dict[f'layer{li}.attn_wq'],
                state_dict[f'layer{li}.lora_q_A'],
                state_dict[f'layer{li}.lora_q_B'],
            )
            # K stays as plain linear (no LoRA on K, standard practice)
            k = linear(x, state_dict[f'layer{li}.attn_wk'])
            # V uses LoRA: v = (W_v + A_v @ B_v) @ x
            v = linear_with_lora(
                x,
                state_dict[f'layer{li}.attn_wv'],
                state_dict[f'layer{li}.lora_v_A'],
                state_dict[f'layer{li}.lora_v_B'],
            )

            keys[li].append(k)
            values[li].append(v)

            # Multi-head attention (same as microgpt)
            x_attn = []
            for h in range(n_head):
                hs = h * head_dim
                q_h = q[hs:hs+head_dim]
                k_h = [ki[hs:hs+head_dim] for ki in keys[li]]
                v_h = [vi[hs:hs+head_dim] for vi in values[li]]
                attn_logits = [
                    sum(q_h[j] * k_h[t][j]
                        for j in range(head_dim)) / head_dim**0.5
                    for t in range(len(k_h))
                ]
                attn_weights = softmax(attn_logits)
                head_out = [
                    sum(attn_weights[t] * v_h[t][j] for t in range(len(v_h)))
                    for j in range(head_dim)
                ]
                x_attn.extend(head_out)

            x = linear(x_attn, state_dict[f'layer{li}.attn_wo'])
            x = [a + b for a, b in zip(x, x_residual)]

            # --- MLP block (same as microgpt, no LoRA here) ---
            x_residual = x
            x = rmsnorm(x)
            x = linear(x, state_dict[f'layer{li}.mlp_fc1'])
            x = [xi.relu() for xi in x]
            x = linear(x, state_dict[f'layer{li}.mlp_fc2'])
            x = [a + b for a, b in zip(x, x_residual)]

        last_hidden = x

    return last_hidden


def classify(name):
    """
    Given a name string, return the probability that it's a Pokémon name.
    Pipeline: tokenize → GPT encoder → classification head → sigmoid
    """
    # Tokenize: BOS + characters + BOS
    tokens = [BOS] + [uchars.index(ch)
                      for ch in name.lower() if ch in uchars] + [BOS]
    # Encode through GPT, get final hidden state
    hidden = gpt_encode(tokens)
    # Classification head: project to single logit, apply sigmoid
    logit = linear(hidden, state_dict['cls_head'])[0]  # single output value
    prob = logit.sigmoid()
    return prob

# =============================================================================
# TRAINING
# =============================================================================


# Build training dataset: list of (name, label) pairs
# label = 1 for Pokémon, 0 for human name
# Balance the dataset: use equal number of positive and negative examples
n_pokemon = len(POKEMON_NAMES)
train_data = []
for name in POKEMON_NAMES:
    train_data.append((name, 1))
for name in HUMAN_NAMES[:n_pokemon]:  # take same count of human names
    train_data.append((name, 0))
random.shuffle(train_data)

print(
    f"\nTraining examples: {len(train_data)} ({n_pokemon} Pokémon + {n_pokemon} human)")

# Adam optimizer buffers
learning_rate = 0.005
beta1, beta2, eps_adam = 0.85, 0.99, 1e-8
m_buf = [0.0] * len(params)
v_buf = [0.0] * len(params)

# Training loop
num_epochs = 3  # pass through the full dataset this many times
num_steps = num_epochs * len(train_data)
print(f"Total training steps: {num_steps}")
print(f"\n--- Training ---")

step = 0
for epoch in range(num_epochs):
    random.shuffle(train_data)
    epoch_loss = 0
    correct = 0

    for name, label in train_data:
        # Forward pass: get probability of being a Pokémon
        prob = classify(name)

        # Binary cross-entropy loss:
        #   label=1 (pokemon): loss = -log(prob)
        #   label=0 (human):   loss = -log(1 - prob)
        if label == 1:
            loss = -(prob.log())
        else:
            loss = -((Value(1) - prob).log())

        # Track accuracy
        predicted = 1 if prob.data > 0.5 else 0
        if predicted == label:
            correct += 1
        epoch_loss += loss.data

        # Backward pass
        loss.backward()

        # Adam update with linear LR decay
        lr_t = learning_rate * (1 - step / num_steps)
        for i, p in enumerate(params):
            m_buf[i] = beta1 * m_buf[i] + (1 - beta1) * p.grad
            v_buf[i] = beta2 * v_buf[i] + (1 - beta2) * p.grad ** 2
            m_hat = m_buf[i] / (1 - beta1 ** (step + 1))
            v_hat = v_buf[i] / (1 - beta2 ** (step + 1))
            p.data -= lr_t * m_hat / (v_hat ** 0.5 + eps_adam)
            p.grad = 0

        step += 1
        if step % 50 == 0:
            print(
                f"  step {step:5d}/{num_steps} | loss {loss.data:.4f} | prob {prob.data:.4f} | label {label} | name: {name}")

    acc = correct / len(train_data) * 100
    avg_loss = epoch_loss / len(train_data)
    print(
        f"\n  Epoch {epoch+1}/{num_epochs} | avg loss: {avg_loss:.4f} | accuracy: {acc:.1f}%\n")

# =============================================================================
# INFERENCE
# =============================================================================

print("=" * 60)
print("POKÉMON NAME CLASSIFIER")
print("=" * 60)

# Test on known Pokémon names (should be high confidence)
test_pokemon = ["pikachu", "charizard", "mewtwo", "snorlax", "gengar",
                "bulbasaur", "eevee", "lucario", "gardevoir", "rayquaza"]

# Test on human names (should be low confidence)
test_human = ["james", "sarah", "michael", "emma", "olivia",
              "robert", "jessica", "david", "jennifer", "william"]

# Test on made-up names (the fun part — does it "feel" like a pokemon?)
test_custom = ["zorblax", "flamewing", "tundrix", "sparkora", "gloomfang",
               "thunderix", "voltasaur", "aquamew", "darkrai", "john"]

print("\n--- Known Pokémon names ---")
for name in test_pokemon:
    prob = classify(name)
    bar = "█" * int(prob.data * 30)
    verdict = "✓ Pokémon!" if prob.data > 0.5 else "✗ Not Pokémon"
    print(f"  {name:15s} | {prob.data*100:5.1f}% | {bar:30s} | {verdict}")

print("\n--- Human names ---")
for name in test_human:
    prob = classify(name)
    bar = "█" * int(prob.data * 30)
    verdict = "✓ Pokémon!" if prob.data > 0.5 else "✗ Not Pokémon"
    print(f"  {name:15s} | {prob.data*100:5.1f}% | {bar:30s} | {verdict}")

print("\n--- Made-up / ambiguous names ---")
for name in test_custom:
    prob = classify(name)
    bar = "█" * int(prob.data * 30)
    verdict = "✓ Pokémon!" if prob.data > 0.5 else "✗ Not Pokémon"
    print(f"  {name:15s} | {prob.data*100:5.1f}% | {bar:30s} | {verdict}")

# =============================================================================
# INTERACTIVE MODE
# =============================================================================

print("\n" + "=" * 60)
print("INTERACTIVE MODE - Type a name to classify (or 'quit' to exit)")
print("=" * 60)

while True:
    try:
        name = input("\nEnter a name: ").strip()
    except EOFError:
        break
    if name.lower() in ('quit', 'exit', 'q'):
        break
    if not name:
        continue

    # Check if all characters are in our vocabulary
    unknown_chars = [ch for ch in name.lower() if ch not in uchars]
    if unknown_chars:
        print(f"  Warning: unknown characters {unknown_chars} will be skipped")

    prob = classify(name)
    confidence = prob.data * 100

    print(f"\n  Name:       {name}")
    print(f"  Pokémon:    {confidence:.1f}% confidence")
    print(f"  Not Pokémon: {100-confidence:.1f}% confidence")

    bar = "█" * int(prob.data * 40)
    empty = "░" * (40 - int(prob.data * 40))
    print(f"  [{bar}{empty}]")

    if confidence > 80:
        print(f"  → Strong Pokémon vibes! This could totally be a Pokémon.")
    elif confidence > 50:
        print(f"  → Leans Pokémon, but not super confident.")
    elif confidence > 20:
        print(f"  → Probably not a Pokémon, but has some unusual qualities.")
    else:
        print(f"  → Definitely sounds like a regular name, not a Pokémon.")

print("\nDone!")
