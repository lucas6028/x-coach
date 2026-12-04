# Web Slinger mask texture

`spider-mask-texture.jpg` is derived from “Spider-Man cosplay.jpg” by
Wikimedia Commons user ManoSolo13241324, used under CC BY-SA 4.0. The
derived texture is shared under the same licence.

- Source: https://commons.wikimedia.org/wiki/File:Spider-Man_cosplay.jpg
- License: https://creativecommons.org/licenses/by-sa/4.0/
- Changes: the masked head was cropped from the photo, rotated 6.3° so the
  eye line is level, centred, and enlarged; everything outside the head's
  outline was replaced with a blurred fill sampled from the mask's red fabric,
  so the texture can wrap past the outline when the player's head turns. At
  runtime it is wrapped around the tracked head, shaded with the light from
  the camera frame, and cut to the head's outline.
