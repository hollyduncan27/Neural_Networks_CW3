# Shared code for NB1, NB2 and NB3 so that all three notebooks use exactly the same setup

import json
import os
import numpy as np
import torch, torch.nn as nn

device = ('cuda' if torch.cuda.is_available() else
          'mps' if torch.backends.mps.is_available() else 'cpu')

# Settings (the same in every notebook)

HIDDEN_UNITS = 256
BATCH = 128                                                # Mini-batch (balance between computation efficiency and gradient stability)
LEARNING_RATE = 0.001                                      # Adam's standard
STEPS = 10000                                              # Every model trains for the same number of steps, whatever the size of its training set
N_EVALS = 60                                               # How many times we measure accuracy and loss during training
N_VAL = 10000                                              # Images held back from the training set to make the validation set
VAL_SEED = 0                                               # Fixes which images are in the validation set (the same in every run)


# Loading the Data:

def to_tensor(dataset):
    X = dataset.data.float().div(255).view(-1, 784)
    return X, dataset.targets.clone()

def split_data(train, test):
    
    # The validation set is the same 10,000 images in every run
    # The other 50,000 training images are the pool we take each training set from
    
    g = torch.Generator().manual_seed(VAL_SEED)
    order = torch.randperm(len(train[0]), generator=g)
    val, pool = order[:N_VAL], order[N_VAL:]
    return {"x_pool": train[0][pool], "y_pool": train[1][pool],
            "x_val": train[0][val], "y_val": train[1][val],
            "x_test": test[0], "y_test": test[1]}

def load_data():
    from torchvision import datasets
    train_dataset = datasets.FashionMNIST('./data', train=True, download=True)
    test_dataset = datasets.FashionMNIST('./data', train=False, download=True)
    return split_data(to_tensor(train_dataset), to_tensor(test_dataset))


# The Model:

def make_model(dropout_rate, hidden_units=HIDDEN_UNITS):
    
    # 2 hidden layers (256 units unless we say otherwise), with dropout after each one (dropout_rate = 0 means no dropout)
    # No dropout on the output layer as we always want all 10 class scores
    
    return torch.nn.Sequential(
        torch.nn.Linear(784, hidden_units), torch.nn.ReLU(), torch.nn.Dropout(dropout_rate),
        torch.nn.Linear(hidden_units, hidden_units), torch.nn.ReLU(), torch.nn.Dropout(dropout_rate),
        
        torch.nn.Linear(hidden_units, 10)                   #There are only 10 types of clothing class in Fashion-MNIST.
    
    ).to(device)

@torch.no_grad()
def evaluate(model, X, y):
    
    # Accuracy and average loss with dropout switched off (model.eval())
    model.eval()
    loss_function = nn.CrossEntropyLoss(reduction='sum')
    correct, total_loss = 0, 0.0
    for i in range(0, len(X), 5000):
        scores = model(X[i:i + 5000])
        total_loss += loss_function(scores, y[i:i + 5000]).item()
        correct += (scores.argmax(1) == y[i:i + 5000]).sum().item()
    return correct / len(X), total_loss / len(X)


# Training One Model:

def train(data, n_train, dropout_rate, seed, steps=STEPS, n_evals=N_EVALS, learning_rate=LEARNING_RATE,
          hidden_units=HIDDEN_UNITS):
    
    # The seed fixes everything random in the run: which n_train images we train on,
    # the starting weights, the order of the mini-batches and the dropout masks.
    # The validation and test sets are the same in every run
    
    torch.manual_seed(seed)                                 #starting weights and dropout masks
    
    g = torch.Generator().manual_seed(seed)                 #which images we train on and the batch order
    
    index = torch.randperm(len(data["x_pool"]), generator=g)[:n_train]
    x_train, y_train = data["x_pool"][index].to(device), data["y_pool"][index].to(device)
    sets = {"train": (x_train, y_train),
            "val": (data["x_val"].to(device), data["y_val"].to(device)),
            "test": (data["x_test"].to(device), data["y_test"].to(device))}

    model = make_model(dropout_rate, hidden_units)
    adam_opt = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = nn.CrossEntropyLoss()
    history = {"step": []}
    for name in sets:
        history[name + "_acc"], history[name + "_loss"] = [], []

    # We check the model more often near the start, because small training sets
    # are learnt (and start to overfit) within the first few hundred steps
    
    eval_steps = set(np.unique(np.geomspace(25, steps, n_evals).astype(int)).tolist())

    position = n_train
    for step in range(1, steps + 1):
        if position >= n_train:                             #new epoch, so shuffle the training set again
            shuffle = torch.randperm(n_train, generator=g).to(device)
            position = 0
        batch = shuffle[position:position + BATCH]
        position += BATCH

        model.train()
        adam_opt.zero_grad()
        loss = loss_function(model(x_train[batch]), y_train[batch])
        loss.backward()
        adam_opt.step()

        if step in eval_steps:
            history["step"].append(step)
            for name, (X, y) in sets.items():
                acc, loss_value = evaluate(model, X, y)
                history[name + "_acc"].append(acc)
                history[name + "_loss"].append(loss_value)

    # "best" is the point with the highest validation accuracy, so every model gets its own
    # best training length, chosen on the validation set and never on the test set.
    # "final" is the end of training, kept so we can compare.
    
    best = int(np.argmax(history["val_acc"]))
    return {"n_train": n_train, "dropout_rate": dropout_rate, "seed": seed, "steps": steps,
            "hidden_units": hidden_units,
            "best": {k: v[best] for k, v in history.items()},
            "final": {k: v[-1] for k, v in history.items()},
            "history": history}


# Running Lots of Models and Saving the Results:

def run_name(n_train, dropout_rate, seed, hidden_units=HIDDEN_UNITS):
    name = f"{n_train}_{dropout_rate}_{seed}"
    if hidden_units != HIDDEN_UNITS:                        #e.g. the wider network in NB2's sensitivity check
        name += f"_h{hidden_units}"
    return name

def run_all(data, sizes, dropout_rates, seeds, cache, quick=True, **settings):
    
    # QUICK = True: just load the saved results
    # QUICK = False: train every model that isn't already saved. The results are saved
    # after every model, so if Colab disconnects we can carry on where we stopped
    
    hidden_units = settings.get("hidden_units", HIDDEN_UNITS)
    results = {}
    if os.path.exists(cache):
        with open(cache) as f:
            results = json.load(f)
    if quick:
        missing = [run_name(n, r, s, hidden_units) for n in sizes for r in dropout_rates for s in seeds
                   if run_name(n, r, s, hidden_units) not in results]
        if missing:
            raise FileNotFoundError(f"{len(missing)} results missing from {cache}, run with QUICK = False first")
        return results

    os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
    for n in sizes:
        for r in dropout_rates:
            for s in seeds:
                if run_name(n, r, s, hidden_units) in results:
                    continue
                result = train(data, n, r, s, **settings)
                results[run_name(n, r, s, hidden_units)] = result
                with open(cache, "w") as f:
                    json.dump(results, f)
                b = result["best"]
                print(f"{n:6d} images | {hidden_units} units | dropout {r:.1f} | seed {s:3d} | best at step {b['step']:5d} | "
                      f"train {b['train_acc']:.4f} | val {b['val_acc']:.4f} | test {b['test_acc']:.4f}")
    return results


# Summarising the Results:

def get_values(results, n_train, dropout_rate, seeds, measure="test_acc", when="best", hidden_units=HIDDEN_UNITS):
    
    #One value per seed
    return np.array([results[run_name(n_train, dropout_rate, s, hidden_units)][when][measure] for s in seeds])

def mean_std(results, n_train, dropout_rate, seeds, measure="test_acc", when="best", hidden_units=HIDDEN_UNITS):
    values = get_values(results, n_train, dropout_rate, seeds, measure, when, hidden_units)
    return values.mean(), values.std(ddof=1)

def best_dropout_rate(results, n_train, dropout_rates, seeds, hidden_units=HIDDEN_UNITS):
    
    # The dropout rate (above 0) with the highest average validation accuracy
    # Chosen on the validation set, never on the test set
    
    return max([r for r in dropout_rates if r > 0],
               key=lambda r: get_values(results, n_train, r, seeds, "val_acc", "best", hidden_units).mean())

def dropout_benefit(results, n_train, dropout_rates, seeds, when="best", hidden_units=HIDDEN_UNITS):
    
    # Test accuracy with the best dropout rate minus without dropout, one value per seed
    # Each seed uses the same training images with and without dropout, so it's a fair pairing
    
    r = best_dropout_rate(results, n_train, dropout_rates, seeds, hidden_units)
    with_dropout = get_values(results, n_train, r, seeds, "test_acc", when, hidden_units)
    without_dropout = get_values(results, n_train, 0.0, seeds, "test_acc", when, hidden_units)
    return r, with_dropout - without_dropout