import csv
from math import hypot
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


SHAPE = '[16 128]'
LINEAR_SHAPE = '[16 128 128]'
DEFAULT_SIZES = (1, 6, 36)
DEFAULT_OUTPUT = Path(__file__).with_name('graph_examples')
PARAMETERS = {
    'MatMulRHS': (('weight', '[128 128]'), ('bias', '[128]')),
    'LayerNorm': (('average', '[128 128]'), ('gamma', '[1 128]'), ('beta', '[1 128]')),
}


class Graph:
    def __init__(self, family, depth, *, initial_input='i0', width=1):
        self.family = family
        self.depth = depth
        self.width = width
        self.input = initial_input
        self.parameters = {}
        self.nodes = []
        self.edges = []

    def operation(self, key, op, sources, *, shared=None):
        shape = LINEAR_SHAPE if op == 'MatMulRHS' else SHAPE
        self.nodes.append((key, op, key, shape, SHAPE))
        self.edges.extend((source, key) for source in sources)
        for name, shape in PARAMETERS.get(op, ()):
            parameter = f'p_{shared or key}_{name}'
            self.parameters[parameter] = shape
            self.edges.append((parameter, key))
        return key

    def data_edges(self):
        return ((source, target) for source, target in self.edges if source not in self.parameters)

    def write_csv(self, path):
        with path.open('w', newline='', encoding='utf-8') as stream:
            stream.write(f'# family={self.family} width={self.width} depth={self.depth}\n')
            writer = csv.writer(stream, lineterminator='\n')
            parameters = ((key, key, shape) for key, shape in self.parameters.items())
            sections = (
                ('inputs', ('id', 'label', 'shape'), [(self.input, self.input, SHAPE)]),
                ('parameters', ('id', 'label', 'shape'), parameters),
                ('nodes', ('id', 'optype', 'label', 'shape', 'shape_out'), self.nodes),
                ('edges', ('src', 'dst'), self.edges),
            )
            for name, header, rows in sections:
                writer.writerow([name])
                writer.writerow(header)
                writer.writerows(rows)
                writer.writerow([])


SCALE = 4
INK = '#182733'
EDGE = '#536779'


def diagram_font(size):
    for name in ('times.ttf', 'LiberationSerif-Regular.ttf', 'DejaVuSerif.ttf'):
        try:
            return ImageFont.truetype(name, size * SCALE)
        except OSError:
            pass
    return ImageFont.load_default(size * SCALE)


class Diagram:
    def __init__(self, width, height, title):
        self.image = Image.new('RGB', (width * SCALE, height * SCALE), 'white')
        self.draw = ImageDraw.Draw(self.image)
        self.fonts = {size: diagram_font(size) for size in (12, 16, 21)}
        self.text((19, 21), title, 21)

    def text(self, point, text, size):
        self.draw.text(self.scale(point), text, fill=INK, font=self.fonts[size], anchor='lm')

    def dot(self, point, radius, *, hollow=False):
        x, y = point
        box = self.scale((x - radius, y - radius, x + radius, y + radius))
        self.draw.ellipse(box, fill='white' if hollow else INK, outline=INK, width=SCALE)

    @staticmethod
    def scale(point):
        return tuple(value * SCALE for value in point)

    def arrow(self, start, end, *, dashed=False, bend=0):
        x, y = start
        tx, ty = end
        dx, dy = tx - x, ty - y
        color = '#35688d' if dashed else EDGE
        segments = max(2, round(hypot(dx, dy) / 2)) if dashed else 1
        points = []
        for step in range(segments + 1):
            t = step / segments
            points.append(self.scale((x + t * dx, y + t * dy + 4 * bend * t * (1 - t))))
        if dashed:
            for i in range(0, segments, 3):
                self.draw.line(points[i:i + 3], fill=color, width=SCALE)
        else:
            self.draw.line(points, fill=color, width=SCALE)

        dy -= 4 * bend
        length = hypot(dx, dy)
        ux, uy = dx / length, dy / length
        bx, by = tx - 7 * ux, ty - 7 * uy
        tip = (end, (bx - 2.8 * uy, by + 2.8 * ux), (bx + 2.8 * uy, by - 2.8 * ux))
        self.draw.polygon([self.scale(point) for point in tip], fill=color)

    def save(self, path):
        size = (self.image.width // 2, self.image.height // 2)
        self.image.resize(size, Image.Resampling.LANCZOS).save(path)
