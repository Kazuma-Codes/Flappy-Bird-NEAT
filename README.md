# Flappy Bird NEAT AI

An AI that learns to play Flappy Bird using the **NEAT (NeuroEvolution of Augmenting Topologies)** algorithm, built on top of [FlapPyBird](https://github.com/sourabhv/FlapPyBird).

![NEAT Neural Network](image.png)

## How It Works

Each bird is controlled by a feedforward neural network evolved with `neat-python` (`config-feedforward.txt`):

- **Population:** 30 birds per generation
- **Inputs (3):** Bird's Y position, distance to top pipe, distance to bottom pipe
- **Output (1):** Jump decision
- **Activation Function:** `tanh`

During training, birds that crash are eliminated, and the best-performing genomes are evolved across generations. The best trained model is saved to `best_bird.pkl`, and training progress is plotted in `fitness_chart.png`.

![Fitness Chart](fitness_chart.png)

## Setup

1. **Create and activate a Python 3.13 virtual environment (PowerShell):**
   ```powershell
   py -3.13 -m venv .venv313
   .\.venv313\Scripts\Activate.ps1
   ```

2. **Install dependencies:**
   ```powershell
   pip install pygame neat-python matplotlib
   ```

## Usage

- **Train the AI:**
  ```powershell
  python train_ai.py
  ```
- **Watch the best trained AI play:**
  ```powershell
  python train_ai.py --play
  ```
- **Play the original game manually:**
  ```powershell
  python main.py
  ```

### Controls (AI Mode)
- **Up / Down Arrow:** Adjust game speed (FPS)
- **Esc:** Quit

## Credits

- **Original Game:** [sourabhv/FlapPyBird](https://github.com/sourabhv/FlapPyBird)
- **NEAT AI Implementation:** [Kazuma-Codes](https://github.com/Kazuma-Codes) — [Flappy-Bird-NEAT](https://github.com/Kazuma-Codes/Flappy-Bird-NEAT)

## License

This project is licensed under the terms of the [LICENSE](LICENSE) file.
