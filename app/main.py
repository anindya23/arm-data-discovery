from app.core.config import get_settings


def main() -> None:
    settings = get_settings()

    print(settings.app_name)
    print(f"Environment: {settings.app_env}")
    print("Phase 1: Scientific metadata ingestion")


if __name__ == "__main__":
    main()
