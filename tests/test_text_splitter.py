from app.text_splitter import split_script


def test_split_script_preserves_paragraphs():
    text = "第一段第一句。第一段第二句。\n\n第二段第一句。"
    chunks = split_script(text, max_chars=90)
    assert len(chunks) == 2
    assert chunks[0].is_paragraph_end is True
    assert chunks[1].is_paragraph_end is True


def test_split_script_respects_first_chunk_max_chars():
    text = (
        "今天我们来聊一个非常有趣的科学问题。"
        "你有没有想过为什么天空是蓝色的呢？"
        "其实这和太阳光进入大气层之后发生的瑞利散射有直接关系，"
        "短波长的蓝光比红光更容易向四面八方散射开来。"
    )
    chunks = split_script(text, max_chars=120, first_chunk_max_chars=40)
    assert len(chunks) >= 2
    assert len(chunks[0].text) <= 40
    assert len(chunks[1].text) > 40


def test_split_long_first_sentence_with_first_chunk_limit():
    text = "这是一个没有句号但是有很多逗号的长开场白，第一部分先说到这里，第二部分再展开更多背景细节，第三部分补充实验结果。"
    chunks = split_script(text, max_chars=120, first_chunk_max_chars=30)
    assert len(chunks) >= 2
    assert len(chunks[0].text) <= 30
