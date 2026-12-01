import argparse
from pathlib import Path

from graph_tools import DEFAULT_OUTPUT, DEFAULT_SIZES, Diagram, Graph


def build_rnn(steps):
    graph = Graph('rnn', steps, initial_input='h0', width=4)
    previous = ['h0'] * graph.width
    for step in range(1, steps + 1):
        current = []
        for branch, state in enumerate(previous):
            neighbor = previous[(branch + 1) % graph.width]
            suffix = f't{step}_j{branch}'
            own = graph.operation(f'own_{suffix}', 'MatMulRHS', [state], shared=f'own_j{branch}')
            mix = graph.operation(f'mix_{suffix}', 'MatMulRHS', [neighbor], shared=f'mix_j{branch}')
            joined = graph.operation(f'join_{suffix}', 'Add', [own, mix])
            current.append(graph.operation(f'hidden_{suffix}', 'ReLU', [joined]))
        previous = current
    return graph


def write_rnn_diagram(graph, path):
    start_y, row_height = 54, 36
    columns = [60 + 65 * branch for branch in range(graph.width)]
    points = {'h0': (sum(columns) / len(columns), start_y)}
    parents = {}
    for source, target in graph.data_edges():
        parents.setdefault(target, []).append(source)
    for key, operation, *_ in graph.nodes:
        if operation == 'ReLU':
            _, step, branch = key.split('_')
            points[key] = (columns[int(branch[1:])], start_y + row_height * int(step[1:]))

    diagram = Diagram(294, start_y + row_height * graph.depth + 20, f'RNN, t = {graph.depth}')
    diagram.text((points['h0'][0] + 8, start_y - 4), 'h₀', 12)
    for step in range(graph.depth + 1):
        diagram.text((14, start_y + row_height * step), f't = {step}', 12)
    for target, (x, y) in points.items():
        if target == 'h0':
            continue
        join, = parents[target]
        states = dict.fromkeys(parents[projection][0] for projection in parents[join])
        for source in states:
            sx, sy = points[source]
            dx = x - sx
            offset = 4 * ((dx > 0) - (dx < 0))
            dashed = source != 'h0' and dx != 0
            bend = 11 if dashed and abs(dx) > 65 else 0
            diagram.arrow((sx + offset, sy + 4), (x - offset, y - 6), dashed=dashed, bend=bend)
    for key, point in points.items():
        diagram.dot(point, 3.8, hollow=key == 'h0')
    diagram.save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rnn-steps', type=int, nargs='+', default=DEFAULT_SIZES)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if min(args.rnn_steps) < 1:
        parser.error('Число шагов должно быть положительным.')
    args.output.mkdir(parents=True, exist_ok=True)

    for steps in args.rnn_steps:
        graph = build_rnn(steps)
        stem = f'rnn-t{steps}'
        graph.write_csv(args.output / f'{stem}.csv')
        write_rnn_diagram(graph, args.output / f'{stem}.png')


if __name__ == '__main__':
    main()
