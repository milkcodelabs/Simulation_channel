from simchan.assemble.video import MAX_CAPTION_WORDS, caption_chunks


def test_short_caption_kept_whole():
    assert caption_chunks("Every morning food appears.", 1.0, 3.0) == [(1.0, 3.0, "Every morning food appears.")]


def test_long_caption_split_evenly_and_timed():
    text = ("If each creature were alone, the math says the best speed is the one that covers the most ground "
            "per unit of energy: the square root of the base cost over the speed cost.")
    chunks = caption_chunks(text, 2.0, 12.0)
    assert " ".join(c[2] for c in chunks) == text
    assert all(len(c[2].split()) <= MAX_CAPTION_WORDS + 2 for c in chunks)
    assert min(len(c[2].split()) for c in chunks) >= 4  # no stray one-word tail
    assert chunks[0][0] == 2.0 and abs(chunks[-1][1] - 12.0) < 1e-9
    assert all(a[1] == b[0] for a, b in zip(chunks, chunks[1:]))


def test_split_prefers_commas():
    text = "Once sprinters burn out, the slowpokes still awake get the leftovers, so the arena stays a mix of both."
    assert caption_chunks(text, 0, 1)[0][2].endswith("leftovers,")
