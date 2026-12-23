# ----------------------------------------------------------------------------
# pymunk
# Copyright (c) 2007-2016 Victor Blomqvist
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# ----------------------------------------------------------------------------

"""PushT's circle shading and polygon outlines also define the keypoint sampling masks."""

import numpy as np
import pygame
from pymunk import pygame_util
from pymunk.space_debug_draw_options import SpaceDebugColor


def light_color(color):
    rgba = np.minimum(1.2 * np.asarray(color, dtype=np.float32), 255)
    return SpaceDebugColor(*rgba)


class DrawOptions(pygame_util.DrawOptions):
    def draw_circle(self, pos, angle, radius, outline_color, fill_color):
        center = pygame_util.to_pygame(pos, self.surface)
        pygame.draw.circle(self.surface, fill_color.as_int(), center, round(radius))
        pygame.draw.circle(self.surface, light_color(fill_color).as_int(), center, round(radius - 4))

    def draw_polygon(self, verts, radius, outline_color, fill_color):
        super().draw_polygon(verts, 2, fill_color, light_color(fill_color))
