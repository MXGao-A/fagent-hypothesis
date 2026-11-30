import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)

from .search import main  # noqa: E402

main()
