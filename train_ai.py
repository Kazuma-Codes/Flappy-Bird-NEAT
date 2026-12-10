# Birds that crash are eliminated.
# argparse = read from command line

import argparse
import os
import pickle
import sys

import neat
import pygame
from pygame.locals import K_DOWN, K_ESCAPE, K_UP, KEYDOWN, QUIT

from src.entities import Background, Floor, Pipes, Player, PlayerMode, Score

# flappy is the file and Flappy is the class
from src.flappy import Flappy

import matplotlib.pyplot as plt

# the current generation number eg 10 = it's on the 10th generation of ai
CURRENT_GENERATION = 0
# the fps or the game speed
CURRENT_FPS = 60
# stores the highest score achieved
HIGH_SCORE = 0
# the cached game config
GAME_CONFIG = None


# caching to store the game configuration when we need it later onwards
# or else we need to initialize the game resources for each object
def get_game_config():
    global GAME_CONFIG
    if GAME_CONFIG is None:
        flappy = Flappy()  # object creation
        GAME_CONFIG = flappy.config
    return GAME_CONFIG


def draw_hud(
    screen: pygame.Surface, gen: int, alive: int, fps: int, high_score: int
):
    font = pygame.font.SysFont("comicsansms", 15, bold=True)
    stats = [
        f"Gen : {gen}",
        f"Alive : {alive}",
        f"High Score : {high_score}",
        f"FPS : {fps} (Up/down)",
    ]
    for i, text in enumerate(stats):
        # black for shadow
        shadow = font.render(text, True, (0, 0, 0))
        # white for the actual label
        label = font.render(text, True, (255, 255, 255))
        # display the text on screen
        screen.blit(shadow, (11, 11 + i * 20))
        screen.blit(label, (10, 10 + i * 20))


def eval_genomes(genomes, config):
    global CURRENT_GENERATION, CURRENT_FPS, HIGH_SCORE
    CURRENT_GENERATION += 1
    # initialize the game and create a clock to control the fps
    game_config = get_game_config()
    clock = pygame.time.Clock()

    # these lists store the birds with their networks and genomes
    store_birds = []
    store_networks = []
    store_genome = []

    for genome_id, genome in genomes:
        # this resets the genome fitness and starts at 0
        genome.fitness = 0.0
        net = neat.nn.FeedForwardNetwork.create(genome, config)
        store_networks.append(net)

        # creates a bird controlled by that neural network
        bird = Player(game_config)
        bird.set_mode(PlayerMode.NORMAL)
        store_birds.append(bird)
        store_genome.append(genome)

    # creates the game environment; all birds share the same game config
    # so all neural networks compete under the same conditions
    background = Background(game_config)
    floor = Floor(game_config)
    pipes = Pipes(game_config)
    score = Score(game_config)

    while len(store_birds) > 0:
        # key or actions
        for event in pygame.event.get():
            # to quit the program or game
            # KEYDOWN: checks if a key was pressed
            if event.type == QUIT or (
                event.type == KEYDOWN and event.key == K_ESCAPE
            ):
                pygame.quit()
                sys.exit()
            # if a key was pressed
            elif event.type == KEYDOWN:
                if event.key == K_UP:
                    # 300 is the max frame rate or fps
                    CURRENT_FPS = min(300, CURRENT_FPS + 30)
                elif event.key == K_DOWN:
                    # 10 is the min frame rate
                    CURRENT_FPS = max(10, CURRENT_FPS - 30)

        # the next incoming pipe
        pipe_ind = 0
        if (
            len(pipes.upper) > 1
            and len(store_birds) > 0
            and store_birds[0].x > (pipes.upper[0].x + pipes.upper[0].w)
        ):
            pipe_ind = 1

        # both top_pipe_bottom and bottom_pipe_top help determine the safe spot
        # bottom edge of the top pipe
        top_pipe_bottom = pipes.upper[pipe_ind].y + pipes.upper[pipe_ind].h
        # top edge of the bottom pipe
        bottom_pipe_top = pipes.lower[pipe_ind].y

        lead_output = 0.0
        for i, bird in enumerate(store_birds):
            store_genome[i].fitness += 0.1
            output = store_networks[i].activate(
                (
                    bird.y,
                    abs(bird.y - top_pipe_bottom),
                    abs(bird.y - bottom_pipe_top),
                )
            )
            if i == 0:
                lead_output = output[0]

            if output[0] > 0.5:
                bird.flap()

        # remove dead birds i.e. birds that collided with pipes, ceiling, or floor
        for i in range(len(store_birds) - 1, -1, -1):
            bird = store_birds[i]
            if bird.collided(pipes, floor) or bird.y <= 0:
                store_genome[i].fitness -= 1.0
                store_birds.pop(i)
                store_networks.pop(i)
                store_genome.pop(i)

        # check if a bird cleared the pipe
        pipe_cleared = False
        for pipe in pipes.upper:
            if len(store_birds) > 0 and store_birds[0].crossed(pipe):
                pipe_cleared = True
                break

        if pipe_cleared:
            score.add()
            if score.score > HIGH_SCORE:
                HIGH_SCORE = score.score
            for g in store_genome:
                g.fitness += 5.0

        if score.score >= 20:
            break

        background.tick()
        pipes.tick()
        floor.tick()
        score.tick()
        for bird in store_birds:
            bird.tick()

        draw_hud(
            game_config.screen,
            CURRENT_GENERATION,
            len(store_birds),
            CURRENT_FPS,
            HIGH_SCORE,
        )
        if len(store_birds) > 0:
            draw_ai_overlay(
                game_config.screen,
                store_birds[0],
                pipes,
                pipe_ind,
                store_genome[0],
                lead_output,
            )
        
        pygame.display.update()
        clock.tick(CURRENT_FPS)


def run_training(config_path: str, generations: int = 50):
    config = neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        config_path,
    )
    pop = neat.Population(config)
    pop.add_reporter(neat.StdOutReporter(True))
    stats = neat.StatisticsReporter()
    pop.add_reporter(stats)
    print("\nStarting NEAT Training")
    print(f"Population: {config.pop_size} birds | Generations: {generations}")
    print("Press UP/DOWN arrows in the game window to adjust speed.\n")
    winner = pop.run(eval_genomes, generations)
    save_fitness_chart(stats)
    with open("best_bird.pkl", "wb") as f:
        pickle.dump(winner, f)
    print("\nTraining Finished!")
    print(
        f"Champion genome saved to 'best_bird.pkl' with fitness: {winner.fitness:.1f}"
    )


def play_champion(config_path: str, model_path: str = "best_bird.pkl"):
    """Loads and watches the trained champion bird play alone."""
    if not os.path.exists(model_path):
        print(f"Error: '{model_path}' not found. Run training first!")
        return
    config = neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        config_path,
    )
    with open(model_path, "rb") as f:
        champion = pickle.load(f)
    net = neat.nn.FeedForwardNetwork.create(champion, config)
    game_config = get_game_config()
    clock = pygame.time.Clock()
    bird = Player(game_config)
    bird.set_mode(PlayerMode.NORMAL)
    background = Background(game_config)
    floor = Floor(game_config)
    pipes = Pipes(game_config)
    score = Score(game_config)
    while True:
        for event in pygame.event.get():
            if event.type == QUIT or (
                event.type == KEYDOWN and event.key == K_ESCAPE
            ):
                pygame.quit()
                sys.exit()
        pipe_ind = 0
        if len(pipes.upper) > 1 and bird.x > (
            pipes.upper[0].x + pipes.upper[0].w
        ):
            pipe_ind = 1
        top_pipe_bottom = pipes.upper[pipe_ind].y + pipes.upper[pipe_ind].h
        bottom_pipe_top = pipes.lower[pipe_ind].y
        output = net.activate(
            (
                bird.y,
                abs(bird.y - top_pipe_bottom),
                abs(bird.y - bottom_pipe_top),
            )
        )
        if output[0] > 0.5:
            bird.flap()
        if bird.collided(pipes, floor) or bird.y <= 0:
            print(f"Game Over! Final Score: {score.score}")
            bird = Player(game_config)
            bird.set_mode(PlayerMode.NORMAL)
            pipes = Pipes(game_config)
            score.reset()
        for pipe in pipes.upper:
            if bird.crossed(pipe):
                score.add()
                break
        background.tick()
        pipes.tick()
        floor.tick()
        score.tick()
        bird.tick()
        pygame.display.update()
        clock.tick(30)


def draw_ai_overlay(
        screen : pygame.Surface,
        bird: Player,
        pipes: Pipes,
        pipe_ind : int,
        genome, 
        output_val:float,

):
    if not pipes.upper:
        return
    pipe_ind = min(pipe_ind, len(pipes.upper) - 1)

    top_corner = (
        pipes.upper[pipe_ind].x,
        pipes.upper[pipe_ind].y + pipes.upper[pipe_ind].h,
    )
    bottom_corner = (pipes.lower[pipe_ind].x, pipes.lower[pipe_ind].y)
    bird_center = (bird.cx, bird.cy)

    pygame.draw.line(screen, (0, 255, 0), bird_center, top_corner, 2)
    pygame.draw.line(screen, (255, 255, 255), bird_center, bottom_corner, 2)

    node_pos = {
        -1: (205, 22),
        -2: (205, 44),
        -3: (205, 66),
        0: (270, 44),
    }

    hidden_keys = [k for k in genome.nodes.keys() if k not in node_pos]
    for idx, hk in enumerate(hidden_keys):
        node_pos[hk] = (237, 22 + idx * 20)

    # draws the connection
    for conn in genome.connections.values():
        if not conn.enabled:
            continue
        in_key, out_key = conn.key
        if in_key in node_pos and out_key in node_pos:
            color = (0, 255, 0) if conn.weight > 0 else (220, 60, 60)
            pygame.draw.line(screen, color, node_pos[in_key], node_pos[out_key], 2)

    # draw the nodes
    for key, pos in node_pos.items():
        if key == 0:
            fill = (0, 255, 0) if output_val > 0.5 else (60, 60, 60)
        # the input nodes
        elif key < 0:
            fill = (100, 180, 255)
        # the hidden nodes
        else:
            fill = (255, 220, 80)

        pygame.draw.circle(screen, fill, pos, 6)
        pygame.draw.circle(screen, (255, 255, 255), pos, 6, 1)
    
def save_fitness_chart(stats: neat.StatisticsReporter, filename: str = "fitness_chart.png"):
    """Plots best and average fitness per generation and saves as an image."""
    generations = range(len(stats.most_fit_genomes))
    best_fitness = [g.fitness for g in stats.most_fit_genomes]
    avg_fitness = stats.get_fitness_mean()

    plt.figure(figsize=(8, 4.5))
    plt.plot(generations, best_fitness, label="Best Fitness", linewidth=2, color="#2ecc71")
    plt.plot(generations, avg_fitness, label="Average Fitness", linewidth=2, linestyle="--", color="#3498db")
    plt.title("NEAT Flappy Bird — Fitness Over Generations")
    plt.xlabel("Generation")
    plt.ylabel("Fitness")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"Fitness chart saved to '{filename}'")

    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Flappy Bird NEAT AI")
    parser.add_argument(
        "--config",
        type=str,
        default="config-feedforward.txt",
        help="Path to NEAT config file",
    )
    # the no of generations to run the training 
    parser.add_argument(
        "--generations",
        type=int,
        # the no. of generations to run the training
        default=50,
        help="Number of generations to run",
    )
    parser.add_argument(
        "--play",
        action="store_true",
        help="Watch the pre-trained champion bird play",
    )
    args = parser.parse_args()
    cfg = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.config)
    if args.play:
        play_champion(cfg)
    else:
        run_training(cfg, generations=args.generations)

