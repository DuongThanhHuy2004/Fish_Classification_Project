"""
Script tự động tải ảnh cá từ iNaturalist API
Tải 200 ảnh/loài cho 20 loài cá
"""

import os
import time
import requests
from pathlib import Path

# ── Cấu hình ──────────────────────────────────────────────────────────────────
SPECIES_LIST = [
    "Abudefduf saxatilis",
    "Abudefduf sexfasciatus",
    "Abudefduf sordidus",
    "Abudefduf troschelii",
    "Abudefduf vaigiensis",
    "Acanthopagrus australis",
    "Acanthurus coeruleus",
    "Acanthurus lineatus",
    "Acanthurus nigrofuscus",
    "Acanthurus sandvicensis",
    "Acanthurus tractus",
    "Acanthurus triostegus",
    "Achoerodus viridis",
    "Aluterus scriptus",
    "Ambloplites rupestris",
    "Ameiurus melas",
    "Ameiurus natalis",
    "Ameiurus nebulosus",
    "Amphiprion clarkii",
    "Ictalurus punctatus",
]

TARGET_PER_SPECIES = 200   # số ảnh muốn tải mỗi loài
OUTPUT_DIR = "dataset"  # thư mục lưu ảnh
DELAY = 0.5                 # giây chờ giữa các request (tránh bị block)
# ──────────────────────────────────────────────────────────────────────────────


def get_taxon_id(species_name: str) -> int | None:
    """Lấy taxon_id từ tên loài"""
    url = "https://api.inaturalist.org/v1/taxa"
    params = {"q": species_name, "rank": "species", "per_page": 1}
    try:
        r = requests.get(url, params=params, timeout=10)
        data = r.json()
        if data["results"]:
            return data["results"][0]["id"]
    except Exception as e:
        print(f"  ⚠ Không lấy được taxon_id cho {species_name}: {e}")
    return None


def get_image_urls(taxon_id: int, target: int) -> list[str]:
    """Lấy danh sách URL ảnh từ iNaturalist (chỉ Research Grade)"""
    urls = []
    page = 1
    per_page = 50  # max của API

    while len(urls) < target:
        params = {
            "taxon_id": taxon_id,
            "quality_grade": "research",  # ảnh đã được xác nhận đúng loài
            "photos": "true",
            "per_page": per_page,
            "page": page,
            "order_by": "votes",
        }
        try:
            r = requests.get(
                "https://api.inaturalist.org/v1/observations",
                params=params,
                timeout=10,
            )
            data = r.json()
            results = data.get("results", [])
            if not results:
                break

            for obs in results:
                for photo in obs.get("photos", []):
                    # Lấy ảnh kích thước "large" (~1024px)
                    url = photo.get("url", "").replace("square", "large")
                    if url:
                        urls.append(url)
                        if len(urls) >= target:
                            break
                if len(urls) >= target:
                    break

            page += 1
            time.sleep(DELAY)

        except Exception as e:
            print(f"  ⚠ Lỗi khi lấy URL trang {page}: {e}")
            break

    return urls[:target]


def download_image(url: str, save_path: Path) -> bool:
    """Tải 1 ảnh về máy"""
    try:
        r = requests.get(url, timeout=15, stream=True)
        if r.status_code == 200:
            with open(save_path, "wb") as f:
                for chunk in r.iter_content(1024):
                    f.write(chunk)
            return True
    except Exception:
        pass
    return False


def download_species(species_name: str, target: int, base_dir: Path):
    """Tải toàn bộ ảnh cho 1 loài"""
    folder_name = species_name.replace(" ", "_")
    save_dir = base_dir / folder_name
    save_dir.mkdir(parents=True, exist_ok=True)

    # Đếm ảnh đã có (để resume nếu chạy lại)
    existing = list(save_dir.glob("*.jpg"))
    already = len(existing)
    if already >= target:
        print(f"  ✅ Đã đủ {already} ảnh, bỏ qua.")
        return

    need = target - already
    print(f"  📡 Đang lấy taxon_id...")
    taxon_id = get_taxon_id(species_name)
    if not taxon_id:
        print(f"  ❌ Không tìm thấy loài trên iNaturalist.")
        return

    print(f"  🔍 taxon_id = {taxon_id}, cần tải thêm {need} ảnh...")
    urls = get_image_urls(taxon_id, target)  # lấy dư để bù ảnh lỗi

    downloaded = already
    failed = 0
    for i, url in enumerate(urls):
        if downloaded >= target:
            break
        filename = save_dir / f"{folder_name}_{downloaded+1:04d}.jpg"
        if filename.exists():
            downloaded += 1
            continue
        ok = download_image(url, filename)
        if ok:
            downloaded += 1
        else:
            failed += 1
        # Progress mỗi 10 ảnh
        if (i + 1) % 10 == 0:
            print(f"    ... {downloaded}/{target} ảnh ({failed} lỗi)")
        time.sleep(DELAY)

    print(f"  ✅ Xong: {downloaded} ảnh ({failed} lỗi)")


def main():
    base_dir = Path(OUTPUT_DIR)
    base_dir.mkdir(exist_ok=True)

    print(f"🐟 Bắt đầu tải {len(SPECIES_LIST)} loài cá từ iNaturalist")
    print(f"📁 Lưu vào thư mục: {base_dir.resolve()}\n")

    for idx, species in enumerate(SPECIES_LIST, 1):
        print(f"[{idx}/{len(SPECIES_LIST)}] {species}")
        download_species(species, TARGET_PER_SPECIES, base_dir)
        print()

    print("🎉 Hoàn thành! Kiểm tra thư mục:", base_dir.resolve())


if __name__ == "__main__":
    main()