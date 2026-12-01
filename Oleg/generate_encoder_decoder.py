import argparse
from math import hypot
from pathlib import Path

from graph_tools import DEFAULT_OUTPUT, DEFAULT_SIZES, Diagram, Graph


def build_encoder_decoder(depth):
    graph = Graph('encoder_decoder', depth)
    points = {'i0': (84, 69)}

    def add(key, operation, sources, x, y):
        graph.operation(key, operation, sources)
        points[key] = (x, y)
        return key

    previous = 'i0'
    for level in range(1, depth + 1):
        y = 124 + 86 * (level - 1)
        previous = add(f'enc{level}', 'MatMulRHS', [previous], 84, y)
        add(f'skip{level}', 'MatMulRHS', [previous], 242, y)

    previous = add('bridge', 'MatMulRHS', [previous], 242, 188 + 86 * (depth - 1))
    for level in range(depth, 0, -1):
        y = 124 + 86 * (level - 1)
        decoded = add(f'dec{level}', 'MatMulRHS', [previous], 391, y + 28)
        merged = add(f'join{level}', 'Add', [decoded, f'skip{level}'], 391, y)
        previous = add(f'norm{level}', 'LayerNorm', [merged], 391, y - 28)
    return graph, points


def write_encoder_decoder_diagram(graph, points, path):
    height = 220 + 86 * (graph.depth - 1)
    diagram = Diagram(540, height, f'Энкодер–декодер, d = {graph.depth}')
    for source, target in graph.data_edges():
        x, y = points[source]
        tx, ty = points[target]
        length = hypot(tx - x, ty - y)
        dx, dy = (tx - x) / length, (ty - y) / length
        diagram.arrow((x + 6 * dx, y + 6 * dy), (tx - 7 * dx, ty - 7 * dy))

    labels = {'i0': 'Вход'} | {key: op for key, op, *_ in graph.nodes}
    for key, (x, y) in points.items():
        text_y = y - 12 if key.startswith(('enc', 'skip')) else y
        if key == 'bridge':
            text_y = y + 15
        diagram.dot((x, y), 4.5)
        diagram.text((x + 10, text_y), labels[key], 16)
    diagram.save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--depth', type=int, nargs='+', default=DEFAULT_SIZES, help='число уровней энкодера и декодера')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if min(args.depth) < 1:
        parser.error('Глубина должна быть положительной.')
    args.output.mkdir(parents=True, exist_ok=True)

    for depth in args.depth:
        graph, points = build_encoder_decoder(depth)
        stem = f'skip-cascade-d{depth}'
        graph.write_csv(args.output / f'{stem}.csv')
        write_encoder_decoder_diagram(graph, points, args.output / f'{stem}.png')


if __name__ == '__main__':
    main()
