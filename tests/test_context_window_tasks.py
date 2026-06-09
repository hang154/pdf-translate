from local_pdf_translator.context_translator import PageText, build_context_window_tasks


def test_build_context_window_tasks_uses_large_context_with_small_targets() -> None:
    pages = [PageText(page_number=index, text=f"page {index} " * 120) for index in range(1, 7)]

    tasks = build_context_window_tasks(
        pages,
        context_token_budget=10000,
        target_pages=2,
    )

    assert [task.target_page_start for task in tasks] == [1, 3, 5]
    assert [task.target_page_end for task in tasks] == [2, 4, 6]
    assert all(task.context_page_start == 1 for task in tasks)
    assert all(task.context_page_end == 6 for task in tasks)
    assert all(task.context_token_estimate > task.target_token_estimate for task in tasks)
