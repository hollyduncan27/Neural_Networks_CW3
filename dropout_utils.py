import matplotlib.pyplot as plt
import numpy as np

def mean_std(values):
    mean = np.mean(values, axis=0)
    if len(values) > 1:
        std = np.std(values, axis=0, ddof=1)
    else:
        std = 0
    return mean, std

def figure(title, xlabel, ylabel, log=False, zero=False):
    fig, ax = plt.subplots(figsize=(7,5))
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.2)
    if log:
        ax.set_xscale('log')
    if zero:
        ax.axhline(0, color='grey', linestyle='--')
    return fig, ax

def line(ax, x, values, label, color=None, linestyle='-', shade=False):
    means = []
    stds = []
    for group in values:
        mean, std = mean_std(group)
        means.append(mean)
        stds.append(std)
    means = np.array(means)
    stds = np.array(stds)
    line, = ax.plot(x, means, marker='o', label=label, color=color, linestyle=linestyle)
    if shade: 
        ax.fill_between(x, means-stds, means+stds, color=line.get_color(), alpha=0.15)
    else:
        valid = np.isfinite(stds)
        if np.any(valid):
            ax.errorbar(np.array(x)[valid], means[valid], yerr=stds[valid], fmt='none', color=line.get_color(), capsize=3)

def rates(runs):
    rates = set()
    for seed in runs:
        rates.update(runs[seed])
    return sorted(rates)

def accuracy(runs, seed, rate, evaluation, tests=None):
    if evaluation == "test":
        return 100 * tests[seed][rate]['Test Accuracy']
    return 100 * runs[seed][rate]['validation'][-1]

def values(runs, rate, evaluation='validation', tests=None, paired=False):
    values = []
    for seed in runs:
        value = accuracy(runs, seed, rate, evaluation, tests)
        if paired:
            value -= accuracy(runs, seed, 0, evaluation, tests)
        values.append(value)
    return values

def learning(results, dropout, seed, loss):
    if loss:
        keys = ['train_loss', 'validation_loss']
        metric = 'loss'
        ylabel = 'Mean loss'
        scale = 1
    else:
        keys = ['train', 'validation']
        metric = 'accuracy'
        ylabel = 'Accuracy (%)'
        scale = 100
    #Mutliple Dropout Rates
    if np.isscalar(dropout):
        dropout = [dropout]
    fig, ax = figure(f'Training and Validation {metric} (p={dropout})', 'Epoch', ylabel)
    seeds = list(results) if seed is None else [seed]
    for i, rate in enumerate(dropout):
        color = f'C{i}'
        for key, label, style in zip(keys, ['Training', 'Validation'], ['-', '--']):
            histories = np.array([results[s][rate][key] for s in seeds])* scale
            mean, std = mean_std(histories)
            epochs = np.arange(1, len(mean) + 1)
            line, = ax.plot(epochs, mean, label=f'{label} (p={rate})', linestyle=style, color=color)
            color = line.get_color()
            ax.fill_between(epochs, mean - std, mean + std, color=line.get_color(), alpha=0.15)
    ax.legend()
    return fig

def plot_learning_accuracy(results, dropout=0.0, seed=None):
    """Graph 1: NB1 accuracy histories."""
    return learning(results, dropout, seed, False)


def plot_learning_loss(results, dropout=0.0, seed=None):
    """Graph 2: NB1 loss histories."""
    return learning(results, dropout, seed, True)

def plot_miniature_experiment(results, moderate_dropout=0.3, total_train=54000):
    """Graph 3: miniature results in NB2 format."""
    fig, ax = figure('Miniature experiment', 'Number of training images', 'Validation accuracy (%)')
    fractions = sorted(results)
    x = np.arange(len(fractions))
    for rate, offset, color in [(0, -0.18, 'grey'), (moderate_dropout, 0.18, 'tab:blue')]:
        means = []
        for fraction in fractions:
            means.append(np.mean(values(results[fraction], rate)))
        ax.bar(x + offset, means, width=0.36, label=f'p={rate}', color=color)
    ax.set_xticks(x, [int(p * total_train) for p in fractions])
    ax.legend()
    return fig

def size_plot(results, dropout_rates, total_train, evaluation, test_results, benefit, selected_rates):
    ylabel = f'{evaluation.title()} accuracy (%)'
    title = 'Accuracy by dataset size'
    if benefit:
        ylabel = f'{evaluation.title()} Accuracy Improvement (pp)'
        title = 'Paired Dropout Benefit'
    fig, ax = figure(title, 'Number of Training Images', ylabel, log=True, zero=benefit)
    fractions = sorted(results)
    sizes = [int(p * total_train) for p in fractions]
    for rate in dropout_rates:
        grouped_values = []
        for fraction in fractions:
            tests = None if test_results is None else test_results[fraction]
            grouped_values.append(values(results[fraction], rate, evaluation, tests, paired=benefit))
        line(ax, sizes, grouped_values, f'Dropout {rate}', shade=not benefit)
    if selected_rates is not None:
        grouped_values = []
        for fraction in fractions:
            tests = None if test_results is None else test_results[fraction]
            grouped_values.append(values(results[fraction], selected_rates[fraction], evaluation, tests, paired=benefit))
        line(ax, sizes, grouped_values, 'Selected dropout', shade=not benefit)
    ax.legend()
    return fig

def plot_accuracy_vs_size(results, dropout_rates, total_train=54000, evaluation='validation', test_results=None, selected_rates=None):
    return size_plot(results, dropout_rates, total_train, evaluation, test_results, False, selected_rates)


def plot_dropout_benefit(results, dropout_rates, total_train=54000, evaluation='validation', test_results=None, selected_rates=None):
    return size_plot(results, dropout_rates, total_train, evaluation, test_results, True, selected_rates)


def plot_optimal_dropout(selected_rates, total_train=54000):
    """Pass a dictionary of dataset fractions and already selected dropout rates."""
    fig, ax = figure('Selected dropout', 'Number of training images', 'Dropout rate', log=True)
    fractions = sorted(selected_rates)
    sizes = [int(p * total_train) for p in fractions]
    rates = [selected_rates[p] for p in fractions]
    ax.set_yticks([0.0, 0.15, 0.30, 0.45, 0.60, 0.75])
    ax.plot(sizes, rates, 'o-')
    return fig

def plot_accuracy_vs_dropout(results, total_train=54000, representative_sizes=None, evaluation='validation', test_results=None, dropout_rates=None):
    """Graph 7: compare dropout strength for small, middle and large datasets."""
    fig, ax = figure('Effect of dropout strength', 'Dropout rate', f'{evaluation.title()} accuracy (%)')
    fractions = sorted(results)
    if representative_sizes is None:
        representative_sizes = sorted(set(int(fractions[i] * total_train) for i in [0, len(fractions)//2, -1]))
    for fraction in fractions:
        size = int(fraction * total_train)
        if size not in representative_sizes:
            continue
        runs = results[fraction]
        tests = None if test_results is None else test_results[fraction]
        rates = rates(runs) if dropout_rates is None else dropout_rates
        values = []
        for rate in rates:
            values.append(values(runs, rate, evaluation, tests))
        line(ax, rates, values, f'N={size:,}', shade=True, linestyle='--')
    ax.legend()
    return fig

def plot_gap_vs_benefit(results, moderate_dropout=0.3, total_train=54000, evaluation='validation', test_results=None):
    """Graph 8: baseline gap and paired benefit (not a causal test)."""
    fig, ax = figure('Baseline Gap and Dropout Benefit', f'Train - {evaluation} Gap (pp)', f'{evaluation.title()} Accuracy Improvement (pp)', zero=True)
    for fraction in sorted(results):
        runs = results[fraction]
        tests = None if test_results is None else test_results[fraction]
        gaps = []
        for seed in runs:
            gaps.append(100 * runs[seed][0]['train'][-1] - accuracy(runs, seed, 0, evaluation, tests))
        gap = np.mean(gaps)
        benefit, benefit_std = mean_std(values(runs, moderate_dropout, evaluation,tests, paired=True))
        ax.errorbar(gap, benefit, yerr=benefit_std, fmt='o',color='tab:blue', capsize=4)
        ax.annotate(str(int(fraction * total_train)), (gap, benefit), xytext=(4, 4), textcoords='offset points')
    return fig

def sensitivity(results, alternative, labels, title, moderate_dropout, total_train, candidate_rates=None):
    fig, ax = figure(title, 'Number of Training Images', 'Validation Accuracy Improvement (pp)', log=True, zero=True)
    fractions = sorted(set(results) & set(alternative))
    sizes = [int(p * total_train) for p in fractions]
    for data, label, style in zip([results, alternative], labels, ['-', '--']):
        grouped_values = []
        for fraction in fractions:
            if candidate_rates is None:
                rate = moderate_dropout
            else:
                rate = max(candidate_rates, key=lambda r: np.mean(values(data[fraction], r)))
            grouped_values.append(values(data[fraction], rate, paired=True))
        line(ax, sizes, grouped_values, label, linestyle=style)
    ax.legend()
    return fig


def plot_budget_sensitivity(results, alternative_results, labels=('Main budget', 'Alternative budget'), moderate_dropout=0.3, total_train=54000):
    """Graph 9: compare training budgets."""
    return sensitivity(results, alternative_results, labels, 'Training budget sensitivity', moderate_dropout, total_train)


def plot_width_sensitivity(results, wide_results, labels=('256 units', '1024 units'), moderate_dropout=0.3, total_train=54000, candidate_rates=None):
    """Graph 10: compare network widths."""
    return sensitivity(results, wide_results, labels, 'Network Width Sensitivity', moderate_dropout, total_train, candidate_rates)

def plot_training_vs_evaluation(results, test_results=None, dropout_rates=None):
    """Graph 11: NB1 training and validation (or test) accuracy."""
    evaluation = 'validation' if test_results is None else 'test'
    fig, ax = figure('Accuracy and Generalisation gap', 'Dropout Rate', 'Accuracy (%)')
    plot_rates = rates(results) if dropout_rates is None else dropout_rates
    train = []
    unseen = []
    for rate in plot_rates:
        scores = []
        for seed in results:
            scores.append(100 * results[seed][rate]['train'][-1])
        train.append(np.mean(scores))
        unseen.append(np.mean(values(results, rate, evaluation, test_results)))
    ax.plot(plot_rates, train, 'o-', label='Training')
    ax.plot(plot_rates, unseen, 'o--', label=evaluation.title())
    ax.fill_between(plot_rates, train, unseen, alpha=0.15, label='Gap')
    ax.legend()
    return fig

def plot_dropout_heatmap(results, total_train=54000, evaluation='validation', test_results=None):
    """Graph 12: paired mean benefit for each size and rate."""
    fig, ax = figure('Paired dropout benefit heatmap', 'Number of training images', 'Dropout rate')
    fractions = sorted(results)
    rates = sorted(set(rate for p in fractions for rate in rates(results[p])))
    matrix = np.full((len(rates), len(fractions)), np.nan)
    for j, fraction in enumerate(fractions):
        runs = results[fraction]
        tests = None if test_results is None else test_results[fraction]
        for i, rate in enumerate(rates):
            if rate in rates(runs):
                matrix[i, j] = np.mean(values(runs, rate, evaluation, tests, paired=True))
    limit = max(np.nanmax(np.abs(matrix)), 0.000001)
    image = ax.imshow(matrix, origin='lower', aspect='auto', cmap='RdBu', vmin=-limit, vmax=limit)
    ax.set_xticks(range(len(fractions)), [int(p * total_train) for p in fractions], rotation=45)
    ax.set_yticks(range(len(rates)), rates)
    ax.grid(False)
    fig.colorbar(image, ax=ax, label=f'{evaluation.title()} accuracy improvement (pp)')
    return fig

def plot_dropout_activations(rates=(0, 0.2, 0.5, 0.8), n=10000, seed=42):
    """Graph 13: simulate inverted dropout on an array of ones."""
    fig, ax = figure('Inverted dropout: simulated activations', 'Activation value', 'Proportion of activations')
    rng = np.random.default_rng(seed)
    for rate in rates:
        mask = rng.random(n) >= rate
        activations = mask / (1 - rate)
        values, counts = np.unique(activations, return_counts=True)
        ax.plot(values, counts / n, 'o', label=f'p={rate}')
    ax.legend()
    return fig


def plot_relu_coverage():
    """Graph 14: conceptual example, not experimental evidence."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle('Conceptual illustration - not experimental evidence')
    for ax, n in zip(axes, [4, 12]):
        x = np.linspace(0, 1, n)
        y = np.sin(np.pi * x)
        extra_x = []
        extra_y = []
        for i in range(n - 1):
            extra_x.extend([x[i], (x[i] + x[i+1]) / 2])
            extra_y.extend([y[i], (y[i] + y[i+1]) / 2 + 1.5 / (n - 1)])
        extra_x.append(x[-1])
        extra_y.append(y[-1])
        ax.plot(x, y, label='Piecewise-linear fit')
        ax.plot(extra_x, extra_y, '--', label='Alternative fit')
        ax.scatter(x, y, color='black', label='Observations')
        ax.set_title(f'{n} observations')
        ax.set_xlabel('Input')
        ax.set_ylabel('Prediction')
        ax.legend()
    fig.tight_layout()
    return fig


def plot_learning_rate(results, dropout_rates=None):
    """Graph 15: tuning results [learning_rate][seed][dropout]."""
    fig, ax = figure('Learning-rate tuning', 'Learning rate', 'Validation accuracy (%)', log=True)
    learning_rates = sorted(results)
    rates = rates(results[learning_rates[0]]) if dropout_rates is None else dropout_rates
    for rate in rates:
        values = []
        for lr in learning_rates:
            values.append(values(results[lr], rate))
        line(ax, learning_rates, values, f'p={rate}')
    ax.legend()
    return fig


def plot_selected_test_accuracy(results, test_results, selected_rates, total_train=54000):
    return plot_accuracy_vs_size(results, [0], total_train, 'test', test_results, selected_rates)


def plot_selected_test_benefit(results, test_results, selected_rates, total_train=54000):
    return plot_dropout_benefit(results, [], total_train, 'test', test_results, selected_rates)

<<<<<<< HEAD

# TUNING

# Learning rate tuning
def tune(LEARNING_RATES, seeds, epochs,
         train_dataset, validation_dataset, test_dataset,
         random_sample, make_model, train):

    results = {}

    for rate in LEARNING_RATES:
        results[rate] = []

    for seed in seeds:
        x_train, x_validation, x_test, y_train, y_validation, y_test = random_sample(
            train_dataset, validation_dataset, test_dataset, seed)

        for rate in LEARNING_RATES:

            model = make_model(0.0, seed)

            history = train(
                model, x_train, y_train,
                x_validation, y_validation,
                seed, verbose=False,
                epochs=epochs, learning_rate=rate
            )

            validation_accuracy = history["validation"][-1]
            results[rate].append(validation_accuracy)

            print(f"Seed: {seed} | Learning Rate: {rate} | Validation Accuracy: {validation_accuracy:.4f}")

    return results
=======
def plot_generalisation_gap(results, dropout_rates, total_train=54000):
    fig, ax = figure("Generalisation Gap vs Training Dataset Size", "Training Images", "Generalisation Gap (pp)", log=True)
    fractions = sorted(results)
    sizes = [int(p * total_train) for p in fractions]
    for rate in dropout_rates:
        groups = []
        for fraction in fractions:
            runs = results[fraction]
            groups.append([100 * (runs[s][rate]['train'][-1] - runs[s][rate]['validation'][-1]) for s in runs])
        line(ax, sizes, groups, f'Dropout {rate}')
    ax.legend()
    return fig
>>>>>>> 09d0ed3cc99e4cc0958c5e2eaa03833a58fe56cf
