import numpy as np
import pytest
import torch
from PIL import Image

from server.graphics import prompts, style, templates
from server.graphics.tiling import circular_padding, seam_preview


@pytest.mark.parametrize("name", ["bricks", "flagstones", "planks"])
def test_templates_are_seamless_and_binary(name):
    img = templates.render(name, 256, 256, rows=4, cols=4, jitter=0.2, seed=3)
    a = np.asarray(img)
    assert img.mode == "L" and a.shape == (256, 256)
    assert set(np.unique(a)) <= {0, 255} and (a == 255).mean() > 0.02


def test_render_wraps_segments_across_both_edges():
    # One horizontal segment poking 10px past the right edge, one vertical past the bottom.
    img = np.asarray(templates._render(64, 64, [(50, 20, 74, 20), (30, 50, 30, 74)], line=2))
    assert img[20, 55] == 255 and img[20, 5] == 255 and img[20, 30] == 0   # wrapped to the left
    assert img[55, 30] == 255 and img[5, 30] == 255 and img[40, 30] == 0   # wrapped to the top


def test_bricks_round_rows_up_to_even_so_the_bond_wraps():
    a = np.asarray(templates.bricks(120, 120, rows=5, cols=3, jitter=0.0, line=2))
    full_rows = [y for y in range(120) if (a[y] == 255).all()]
    assert {0, 20, 40, 60, 80, 100} <= set(full_rows)  # 6 courses of 20px


def test_templates_are_deterministic_per_seed():
    a = np.asarray(templates.render("flagstones", 128, 128, seed=1))
    b = np.asarray(templates.render("flagstones", 128, 128, seed=1))
    c = np.asarray(templates.render("flagstones", 128, 128, seed=2))
    assert (a == b).all() and not (a == c).all()


def test_circular_padding_wraps_and_restores():
    conv = torch.nn.Conv2d(1, 1, 3, padding=1, bias=False)
    torch.nn.init.ones_(conv.weight)
    net = torch.nn.Sequential(conv, torch.nn.Conv2d(1, 1, 1))  # 1x1 has no padding
    x = torch.zeros(1, 1, 4, 4)
    x[0, 0, 0, 0] = 1.0
    with circular_padding(net) as n:
        assert n == 1
        y = conv(x)
    assert conv.padding_mode == "zeros" and net[1].padding_mode == "zeros"
    assert y[0, 0, -1, -1] == 1.0  # the corner pixel wrapped to the opposite corner
    assert conv(x)[0, 0, -1, -1] == 0.0


def test_circular_padding_restores_on_error():
    conv = torch.nn.Conv2d(1, 1, 3, padding=1)
    with pytest.raises(RuntimeError):
        with circular_padding(conv):
            raise RuntimeError("boom")
    assert conv.padding_mode == "zeros"


def test_seam_preview_is_2x2():
    img = Image.new("RGB", (8, 6), (1, 2, 3))
    assert seam_preview(img).size == (16, 12)


class _Tok:
    bos_token_id, eos_token_id, pad_token_id = 1, 2, 0

    def __call__(self, text, add_special_tokens=False):
        class R:
            input_ids = [10 + (i % 50) for i, _ in enumerate(text.split())]
        return R()


class _Enc(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.calls = []

    @property
    def dtype(self):
        return torch.float32

    @property
    def device(self):
        return torch.device("cpu")

    def forward(self, ids, output_hidden_states=True):
        self.calls.append(ids[0].tolist())
        h = ids[..., None].float().repeat(1, 1, self.dim)
        pooled = torch.full((1, self.dim), float(len(self.calls)))

        class Out(tuple):
            pass
        out = Out((pooled,))
        out.hidden_states = [h, h, h]
        return out


class _Pipe:
    def __init__(self, zeros=True):
        self.tokenizer, self.tokenizer_2 = _Tok(), _Tok()
        self.text_encoder, self.text_encoder_2 = _Enc(4), _Enc(6)

        class C:
            force_zeros_for_empty_prompt = zeros
        self.config = C()


def test_long_prompt_is_chunked_not_truncated():
    pipe = _Pipe()
    enc = prompts.encode_sdxl(pipe, " ".join(["word"] * 160), None, "cpu")
    assert enc.prompt_tokens == 160 and enc.chunks == 3 and not enc.warnings
    k = enc.kwargs
    assert k["prompt_embeds"].shape == (1, 77 * 3, 10)
    assert k["negative_prompt_embeds"].shape == k["prompt_embeds"].shape
    assert float(k["negative_prompt_embeds"].abs().sum()) == 0.0  # force_zeros for empty negative
    first = pipe.text_encoder.calls[0]
    assert len(first) == 77 and first[0] == 1 and first[76] == 2  # bos ... eos, 75 tokens inside
    # pooled comes from the first chunk of the prompt on text_encoder_2
    assert float(k["pooled_prompt_embeds"][0, 0]) == 1.0


def test_negative_is_padded_to_prompt_chunks_and_overlong_warns():
    pipe = _Pipe(zeros=False)
    enc = prompts.encode_sdxl(pipe, " ".join(["w"] * 400), "blurry", "cpu")
    assert enc.chunks == prompts.MAX_CHUNKS and enc.warnings
    assert enc.kwargs["negative_prompt_embeds"].shape[1] == 77 * prompts.MAX_CHUNKS


def test_style_prepare_and_combine():
    tiny = style.prepare(Image.new("RGB", (32, 48), (9, 9, 9)))
    assert tiny.size == (224, 224)
    big = style.prepare(Image.new("RGB", (600, 400)))
    assert big.size == (400, 400)
    a, b = torch.ones(2, 1, 3, 4), torch.zeros(2, 1, 3, 4)
    assert torch.allclose(style.combine([a, b], [3.0, 1.0]), torch.full((2, 1, 3, 4), 0.75))
