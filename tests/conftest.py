import pytest

from annual_report_qa.extraction import extract_pages
from annual_report_qa.library import build_index
from tests import sample_report


@pytest.fixture(scope="session")
def report_path(tmp_path_factory):
    return sample_report.build(tmp_path_factory.mktemp("report") / "meridian.pdf")


@pytest.fixture(scope="session")
def pages(report_path):
    return extract_pages(report_path)


@pytest.fixture(scope="session")
def report(report_path):
    return build_index(report_path, "meridian.pdf")
