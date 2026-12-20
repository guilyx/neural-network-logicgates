# Learning notes: neural-network-logicgates

Built in January 2020 as a side quest to learn how neural networks work from the inside, with nothing but numpy and five logic gates. After reading this you'll know why one neuron can learn AND but never XOR, what a hidden layer buys you, and how backpropagation computes its updates (and how to check that it does).

![Decision boundaries of the perceptron and the network for each gate](decision-boundaries.png)

## Concept map

```mermaid
flowchart LR
  TT[Truth table<br/>4 points in 2D] --> P[Perceptron<br/>one neuron]
  P -->|straight line| LS{Linearly<br/>separable?}
  LS -->|AND OR NAND NOR| OK[learned]
  LS -->|XOR| FAIL[stuck at 0.5]
  FAIL --> H[Hidden layer]
  H --> BP[Backpropagation]
  BP --> GD[Gradient descent<br/>on MSE]
  GD --> LR[Learning rate]
```

- **Truth tables as data**: four points, one target each. [`lib/gate_predictions.py`](../lib/gate_predictions.py#L7-L18)
- **Perceptron**: `f(x·w + b)`, a weighted sum then an activation. [`lib/network.py` `Perceptron`](../lib/network.py#L59-L86)
- **Activation functions** (sigmoid, tanh) and their derivatives, written in terms of the output. [`lib/network.py`](../lib/network.py#L12-L36)
- **Loss**: mean squared error. [`mse`](../lib/network.py#L39-L40)
- **Hidden layer**: 2 → 4 → 1 network. [`NeuralNetwork`](../lib/network.py#L89-L114)
- **Backpropagation + gradient descent**: [`NeuralNetwork.step`](../lib/network.py#L116-L127)
- **Gradient check**: backprop compared to finite differences. [`tests/test_gates.py`](../tests/test_gates.py)
- **Seeing it**: the decision boundary plot. [`scripts/plot_boundaries.py`](../scripts/plot_boundaries.py)

## Flashcards

<details>
<summary><b>Q:</b> What does a single perceptron compute here?</summary>

**A:** `y = f(x·w + b)`: a weighted sum of the two inputs plus a bias, squashed by an activation `f` (sigmoid or tanh). See `Perceptron.predict` in `lib/network.py`. The set of points where `y = 0.5` (sigmoid) is the line `x·w + b = 0`.
</details>

<details>
<summary><b>Q:</b> What does "linearly separable" mean, and which of the five gates are?</summary>

**A:** You can draw one straight line with all the 1s on one side and all the 0s on the other. AND, OR, NAND and NOR are. XOR is not: its 1s sit on opposite corners, (0,1) and (1,0). Look at the top row of the plot above.
</details>

<details>
<summary><b>Q:</b> Why can a single perceptron never learn XOR, however long it trains?</summary>

**A:** Its decision boundary is always a straight line (the activation is monotonic, so thresholding `f(z)` is thresholding `z`). No line splits XOR's corners, so at best it gets 3 of 4 rows right. `test_perceptron_can_never_learn_xor` asserts exactly that for 5 seeds and both activations. This was Minsky and Papert's famous 1969 point.
</details>

<details>
<summary><b>Q:</b> Run <code>python src/main.py gate=xor mode=perceptron seed=0</code>. Why does it output 0.500 for every input?</summary>

**A:** Under squared error, the best a line can do on XOR is to give up: with `w = 0, b = 0` the sigmoid outputs 0.5 everywhere and the MSE is 0.25. Any tilt helps two points and hurts the other two by more. Gradient descent finds that compromise.
</details>

<details>
<summary><b>Q:</b> How does a hidden layer make XOR learnable?</summary>

**A:** Each hidden neuron draws its own line, and the output neuron combines them. Two lines are enough: one hidden unit learns "x1 OR x2", another "x1 AND x2", and the output fires for "OR and not AND", which is XOR. The bottom-right panel of the plot shows the two boundaries forming a band.
</details>

<details>
<summary><b>Q:</b> Two hidden neurons are enough for XOR in theory. Why does <code>NeuralNetwork</code> default to four?</summary>

**A:** Because gradient descent doesn't always find the solution. Measured on seeds 0–49, 10 000 epochs: with 2 hidden neurons XOR was learned 34/50 times (sigmoid) and 42/50 (tanh); with 4 it was 50/50 for both. The failures sit at a local minimum or flat region. More neurons give more ways down the hill.
</details>

<details>
<summary><b>Q:</b> What is backpropagation, in one paragraph?</summary>

**A:** The chain rule applied layer by layer, from the output back. In `NeuralNetwork.step`: `delta_out = (out - y) * f'(out) / n` is dLoss/dz at the output; `delta_hidden = (delta_out @ w2.T) * f'(hidden)` sends it back through the output weights. Each weight's gradient is then "input to that layer" times "delta of that layer": `hidden.T @ delta_out`, `x.T @ delta_hidden`.
</details>

<details>
<summary><b>Q:</b> Why are <code>sigmoid_prime(a)</code> and <code>tanh_prime(a)</code> written with the output <code>a</code>, not the input <code>z</code>?</summary>

**A:** Because the derivative has a neat form in terms of the output: σ'(z) = σ(z)(1 − σ(z)) and tanh'(z) = 1 − tanh²(z). Backprop already has the outputs from the forward pass, so it never needs `z`. The catch: you must pass the output. Passing `z` silently gives wrong gradients.
</details>

<details>
<summary><b>Q:</b> How do you know your backprop is right?</summary>

**A:** Gradient checking. Nudge each weight by ±ε, measure how the loss changes, `(L(w+ε) − L(w−ε)) / 2ε`, and compare with what backprop computed. `test_backprop_matches_numerical_gradient` does this for every weight and bias. Do it once whenever you write backprop by hand.
</details>

<details>
<summary><b>Q:</b> What does the learning rate do, and why is tanh's default (0.1) smaller than sigmoid's (0.5)?</summary>

**A:** It scales every step: `w -= lr * gradient`. Too small and training crawls; too big and it overshoots or diverges. tanh's slope at 0 is 1, sigmoid's is 0.25, so tanh gradients are up to 4× larger and the same step size would be too aggressive. See `DEFAULT_LEARNING_RATE` in `lib/network.py`.
</details>

<details>
<summary><b>Q:</b> What does the bias do? What breaks without it?</summary>

**A:** It shifts the line away from the origin. Without a bias, the boundary must pass through (0,0). For NOR and NAND the input (0,0) must output 1, but `f(0·w) = f(0)` is stuck at 0.5 for sigmoid and 0 for tanh: never a confident 1. Each neuron here has its own bias (`b1` has one entry per hidden neuron).
</details>

<details>
<summary><b>Q:</b> Spot the bug (from the 2020 version): <code>layer3_error = t_outputs - layer3 / t_outputs.shape[0]</code></summary>

**A:** Operator precedence: `/` binds tighter than `-`, so it divided only the prediction by 4, not the error. The intent was `(t_outputs - layer3) / n`. Same version also did `weights -= ...` with `error = target - output`: that climbs the loss instead of descending it. Together they made 23 of the 30 old tests fail (one run, Python 3.13, numpy 2.5). Today's code uses `(out - targets)` with `-=` everywhere, and the gradient check guards it.
</details>

<details>
<summary><b>Q:</b> Spot the bug (also 2020): <code>if layer3_error.any() &lt; error: break</code></summary>

**A:** `.any()` returns a bool ("is any element non-zero?"), so this compared `True`/`False` with 0.05. It was only true when every error was exactly 0, which never happens. The fix is to compare a number: `train_until` stops when `mse(...) < target_loss`.
</details>

<details>
<summary><b>Q:</b> Why use sigmoid or tanh here, and not ReLU?</summary>

**A:** Historical and practical: with 4 hidden neurons, ReLU units can "die" (stuck at 0 with zero gradient) and leave too few to solve XOR. Smooth squashing functions keep a gradient everywhere. In deep nets ReLU wins because sigmoid/tanh gradients vanish when many layers multiply them. Adding ReLU is an exercise below.
</details>

<details>
<summary><b>Q:</b> Interview: "Implement a 2-layer MLP for XOR from scratch in numpy." What's the minimal checklist?</summary>

**A:** Shapes `(n,2)@(2,h)` then `(n,h)@(h,1)`; random init (not zeros, or all hidden neurons stay identical: symmetry); per-neuron biases; forward pass; loss; deltas via chain rule; update with `-=`; loop. Then say how you'd verify it: gradient check, plus watching the loss drop. `lib/network.py` is exactly that, in about 150 lines with comments.
</details>

<details>
<summary><b>Q:</b> Interview: "Why can't you initialise all weights to zero?"</summary>

**A:** Every hidden neuron would compute the same output and get the same gradient, so they'd stay identical forever: 4 neurons acting as 1, which can't learn XOR. Random init breaks the symmetry. Here: `rng.uniform(-1, 1, ...)` in `NeuralNetwork.__init__`. Biases can start at zero because the weights already differ.
</details>

<details>
<summary><b>Q:</b> Full-batch, mini-batch or stochastic gradient descent: which one is this?</summary>

**A:** Full batch: every step uses all 4 truth-table rows (`x` is the whole table), and the gradient is averaged over them (`/ n`). With 4 samples that's free. On real datasets you'd use mini-batches: cheaper steps, and the noise helps escape bad spots.
</details>

## Try it yourself

1. **Add XNOR.** One line in `TRUTH_TABLES`. Predict first: can the perceptron learn it?
   <details><summary>Hint</summary>XNOR is NOT XOR: also not linearly separable. Add it to the plot's `GATES` and look.</details>

2. **Find a seed where 2 hidden neurons fail.** Loop `NeuralNetwork(hidden=2, seed=s)` over seeds and print the final loss on XOR.
   <details><summary>Hint</summary>Failures end with loss near 0.125 or 0.25 and outputs near 0.5 for some rows (sigmoid, seed 9 is one). Plot one: what does its boundary look like?</details>

3. **Plot the loss curve.** Both models store `losses`. Plot perceptron vs network on XOR on a log y-axis.
   <details><summary>Hint</summary>`plt.semilogy(model.model.losses)`. The perceptron flattens at 0.25; the network drops in steps.</details>

4. **Add ReLU.** Add `"relu"` to `ACTIVATIONS` (output layer stays sigmoid). Does XOR still train with 4 hidden neurons? With 2?
   <details><summary>Hint</summary>ReLU's derivative from the output is `(a > 0)`. You'll need separate activations for hidden and output layers.</details>

5. **Swap MSE for binary cross-entropy.** With a sigmoid output, the output delta becomes just `(out - targets) / n`.
   <details><summary>Hint</summary>The `f'(out)` term cancels. Check it with the gradient test, then compare how many epochs XOR needs.</details>

## Go deeper

- Goodfellow, Bengio, Courville, *Deep Learning* (MIT Press, 2016), ch. 6 "Deep Feedforward Networks". Section 6.1 is literally "Example: Learning XOR". Free at https://www.deeplearningbook.org/
- Michael Nielsen, *Neural Networks and Deep Learning*, ch. 1–2 (perceptrons, sigmoid neurons, how backprop works): http://neuralnetworksanddeeplearning.com/
- Stanford CS231n notes: "Backpropagation, Intuitions" and the gradient-checking section of "Neural Networks Part 3": https://cs231n.github.io/
- Minsky & Papert, *Perceptrons* (MIT Press, 1969): the XOR limitation, formally.
- Rumelhart, Hinton & Williams, "Learning representations by back-propagating errors", *Nature* 323 (1986): the paper that made backprop mainstream.
- Rosenblatt, "The perceptron: a probabilistic model for information storage and organization in the brain", *Psychological Review* 65 (1958).
