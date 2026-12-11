"""A decoder-only DPT checkpoint rebuilds the exact model it was cut from."""

import pytest
import torch

import path3d.segmentation as sg


class _TinyEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 4)


@pytest.fixture
def uni2(tmp_path, monkeypatch):
    """Stand in for UNI2-h: a tiny encoder whose 'published' weights are a file."""
    torch.manual_seed(0)
    published = tmp_path / "pytorch_model.bin"
    torch.save(_TinyEncoder().state_dict(), published)
    monkeypatch.setattr(sg.huggingface_hub, "hf_hub_download", lambda **kw: str(published))
    monkeypatch.setattr(sg.timm, "create_model", lambda *a, **kw: _TinyEncoder())
    return published


def _full_checkpoint(path, *, tune_encoder=False):
    model = sg.build_dpt_model(num_classes=5)
    with torch.no_grad():
        for p in model.decoder.parameters():
            p.add_(0.5)          # a trained decoder, not the initial one
        if tune_encoder:
            model.encoder.proj.weight.add_(1e-3)
    sg.save_dpt_model(model, path)
    return model


def test_decoder_rebuilds_the_full_model(uni2, tmp_path):
    full = _full_checkpoint(tmp_path / "full.pt")
    summary = sg.save_dpt_decoder(tmp_path / "full.pt", tmp_path / "dec.pt")
    assert summary["num_classes"] == 5

    saved = torch.load(tmp_path / "dec.pt", weights_only=True)
    assert not any(k.startswith("encoder.") for k in saved["state_dict"])

    rebuilt = sg.load_dpt_model(tmp_path / "dec.pt", 5)
    want, got = full.state_dict(), rebuilt.state_dict()
    assert want.keys() == got.keys()
    assert all(torch.equal(want[k], got[k]) for k in want)


def test_full_checkpoints_still_load(uni2, tmp_path):
    full = _full_checkpoint(tmp_path / "full.pt")
    loaded = sg.load_dpt_model(tmp_path / "full.pt", 5)
    assert all(torch.equal(v, loaded.state_dict()[k]) for k, v in full.state_dict().items())


def test_fine_tuned_encoder_is_refused(uni2, tmp_path):
    _full_checkpoint(tmp_path / "full.pt", tune_encoder=True)
    with pytest.raises(ValueError, match="fine-tuned"):
        sg.save_dpt_decoder(tmp_path / "full.pt", tmp_path / "dec.pt")


def test_decoder_refuses_a_different_encoder(uni2, tmp_path):
    _full_checkpoint(tmp_path / "full.pt")
    sg.save_dpt_decoder(tmp_path / "full.pt", tmp_path / "dec.pt")

    weights = torch.load(uni2, weights_only=True)
    weights["proj.bias"] = weights["proj.bias"] + 1.0   # UNI2-h changed upstream
    torch.save(weights, uni2)
    with pytest.raises(ValueError, match="different encoder"):
        sg.load_dpt_model(tmp_path / "dec.pt", 5)


def test_class_count_mismatch_is_refused(uni2, tmp_path):
    _full_checkpoint(tmp_path / "full.pt")
    sg.save_dpt_decoder(tmp_path / "full.pt", tmp_path / "dec.pt")
    with pytest.raises(ValueError, match="num_classes"):
        sg.load_dpt_model(tmp_path / "dec.pt", 4)
