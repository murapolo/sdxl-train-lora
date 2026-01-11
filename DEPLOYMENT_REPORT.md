# Отчёт о деплое SDXL LoRA Trainer на Replicate

## Краткое резюме

**Цель:** Задеплоить адаптированный Kohya SDXL LoRA Trainer на платформу Replicate для облачного обучения моделей.

**Результат:** Успешный деплой через GitHub Actions после решения 12 критических проблем.

**Ключевое решение:** Отказ от локальной сборки Docker в пользу GitHub Actions CI/CD.

---

## Хронология проблем и решений

---

## Фаза 1: Локальная разработка (Windows + WSL)

### 1.1 WSL сломан (I/O error)

**Ошибка:**
```
execvpe(/bin/bash) failed: I/O error
```

**Контекст:** При попытке запустить любую команду в WSL Ubuntu получали I/O error. Вероятно, произошло после обновления Windows или некорректного завершения работы.

**Решение:** Полная переустановка Ubuntu в WSL:
```bash
wsl --unregister Ubuntu
wsl --install -d Ubuntu
```

**Потерянное время:** ~30 минут на диагностику и переустановку.

---

### 1.2 Cog не работает на Windows

**Ошибка:**
```
/usr/bin/bash: line 1: cog: command not found
```

**Контекст:** Cog - это CLI инструмент от Replicate для упаковки ML моделей в Docker контейнеры. Распространяется только в виде Linux бинарника.

**Попытки решения:**
1. ❌ Установка через pip - не существует
2. ❌ Запуск Windows-версии - не существует
3. ✅ Установка внутри WSL Ubuntu

**Решение:**
```bash
sudo curl -o /usr/local/bin/cog -L https://github.com/replicate/cog/releases/latest/download/cog_linux_x86_64
sudo chmod +x /usr/local/bin/cog
```

---

### 1.3 Docker не найден в WSL

**Ошибка:**
```
The command 'docker' could not be found in this WSL 2 distro.
We recommend to activate the WSL integration in Docker Desktop settings.
```

**Контекст:** После переустановки Ubuntu WSL потеряла интеграцию с Docker Desktop.

**Решение:**
1. Docker Desktop → Settings → Resources → WSL Integration
2. Включить тумблер для "Ubuntu"
3. Apply & Restart

**Важно:** Каждый раз при переустановке WSL дистрибуции нужно заново включать интеграцию.

---

## Фаза 2: Локальная сборка Docker образа

### 2.1 Exit code 137 (Out of Memory)

**Ошибка:**
```
Exit code 137
```

**Контекст:** При выполнении `cog push` Docker билд падает с кодом 137. Это означает, что процесс был убит OOM Killer.

**Анализ:**
- Exit code 137 = 128 + 9 = SIGKILL
- Docker образ с CUDA + PyTorch требует 10+ GB RAM при сборке
- WSL по умолчанию использует 50% RAM хоста

**Решение:** Увеличить память WSL. Создать файл `C:\Users\<username>\.wslconfig`:
```ini
[wsl2]
memory=32GB
processors=8
swap=32GB
```

После изменения:
```bash
wsl --shutdown
```

---

### 2.2 Диск C: переполнен

**Симптомы:**
```
Filesystem      Size  Used Avail Use% Mounted on
C:\             224G  222G  2.2G 100% /mnt/c
O:\             932G  634G  299G  68% /mnt/o
```

**Контекст:** Docker Desktop хранит все образы в файле `ext4.vhdx` на диске C:. Один CUDA образ может занимать 15-20 GB.

**Попытки решения:**
1. ❌ Docker system prune - недостаточно
2. ❌ Удаление неиспользуемых образов - недостаточно
3. ❌ Смена пути в Docker Desktop - зависает
4. ✅ Использование GitHub Actions

---

### 2.3 Docker Desktop зависает при смене пути

**Симптомы:**
- Изменение Disk image location в Docker Desktop
- UI зависает на минуты
- После рестарта путь возвращается к C:

**Причина:** Docker пытается скопировать огромный `ext4.vhdx` (50+ GB) и не справляется.

**Решение:** Отказаться от локальной сборки, использовать GitHub Actions.

---

## Фаза 3: GitHub Actions CI/CD

### 3.1 Workflow висит в "Pending"

**Симптомы:** GitHub Actions workflow в статусе "Queued" часами без прогресса.

**Причина:** В workflow был указан платный runner:
```yaml
runs-on: ubuntu-latest-4-cores  # Требует GitHub Team/Enterprise!
```

**Решение:** Заменить на бесплатный runner:
```yaml
runs-on: ubuntu-latest
```

**Платные runners (избегать на бесплатном плане):**
| Runner | Требует |
|--------|---------|
| `ubuntu-latest-4-cores` | GitHub Team |
| `ubuntu-latest-8-cores` | GitHub Team |
| `ubuntu-latest-16-cores` | GitHub Enterprise |
| `macos-latest-xlarge` | GitHub Team |

---

### 3.2 ImportError: cached_download

**Ошибка:**
```
ImportError: cannot import name 'cached_download' from 'huggingface_hub'
```

**Контекст:** Старые версии `diffusers` использовали функцию `cached_download` из `huggingface_hub`, которая была удалена в новых версиях.

**Исходные версии в cog.yaml:**
```yaml
- diffusers==0.25.0
- transformers==4.36.0
- accelerate==0.25.0
- huggingface_hub>=0.19.0  # Проблема здесь!
```

**Проблема:** `>=0.19.0` может установить последнюю версию (0.30+), где `cached_download` удалён.

**Решение - совместимые версии:**
```yaml
- diffusers==0.27.2
- transformers==4.40.0
- accelerate==0.29.0
- safetensors==0.4.3
- huggingface_hub==0.22.2  # ПИННИНГ!
```

**Урок:** Всегда пиннить версии ML библиотек. `>=` опасен в продакшене.

---

### 3.3 KeyError: enum 'base_model'

**Ошибка:**
```
File "pydantic/schema.py", line 889, in pydantic.schema.field_singleton_schema
KeyError: <enum 'base_model'>
```

**Контекст:** Cog использует Pydantic v1 для генерации OpenAPI схемы. При использовании `choices` в `Input()` Cog создаёт enum, который Pydantic v1 не может сериализовать.

**Проблемный код:**
```python
base_model: str = Input(
    description="Base SDXL model",
    choices=["pony", "illustrious", "noobai-eps", "noobai-vpred", "animagine", "sdxl", "custom"],
    default="illustrious"
)
```

**Решение - перенести варианты в description:**
```python
base_model: str = Input(
    description="Base SDXL model: pony, illustrious, noobai-eps, noobai-vpred, animagine, sdxl, or custom",
    default="illustrious"
)
```

**Все параметры, требующие исправления:**
1. `base_model` - модель
2. `resolution` - разрешение
3. `lr_scheduler` - планировщик LR
4. `lora_type` - тип LoRA
5. `optimizer` - оптимизатор
6. `precision` - точность

**Урок:** Cog + Pydantic v1 не поддерживает `choices`. Использовать description.

---

### 3.4 Недостаточно места на диске

**Возможная ошибка:**
```
No space left on device
```

**Контекст:** GitHub runner имеет ~14GB свободного места по умолчанию. CUDA + PyTorch образ может занимать 15+ GB.

**Превентивное решение - очистка диска:**
```yaml
- name: Free disk space
  uses: jlumbroso/free-disk-space@v1.3.1
  with:
    tool-cache: false
    docker-images: false
```

Это освобождает ~30GB, удаляя:
- Android SDK (~10GB)
- .NET SDK (~3GB)
- Haskell (~5GB)
- Swift (~2GB)
- PHP, PowerShell, и другие

---

## Финальная рабочая конфигурация

### Структура проекта
```
replicate-sdxl-trainer/
├── .github/
│   └── workflows/
│       └── push-to-replicate.yml
├── cog.yaml
├── train.py
├── predict.py
├── TROUBLESHOOTING.md
└── DEPLOYMENT_REPORT.md
```

### .github/workflows/push-to-replicate.yml
```yaml
name: Push to Replicate

on:
  push:
    branches:
      - main
  workflow_dispatch:

jobs:
  push:
    runs-on: ubuntu-latest
    steps:
      - name: Free disk space
        uses: jlumbroso/free-disk-space@v1.3.1
        with:
          tool-cache: false
          docker-images: false

      - name: Checkout
        uses: actions/checkout@v4

      - name: Setup Cog
        uses: replicate/setup-cog@v2
        with:
          token: ${{ secrets.REPLICATE_API_TOKEN }}

      - name: Push to Replicate
        run: |
          cog push r8.im/murapolo/sdxl-train-lora
```

### cog.yaml (ключевые части)
```yaml
build:
  gpu: true
  cuda: "11.8"
  python_version: "3.10"

  python_packages:
    - torch==2.1.1
    - torchvision==0.16.1
    - diffusers==0.27.2
    - transformers==4.40.0
    - accelerate==0.29.0
    - safetensors==0.4.3
    - huggingface_hub==0.22.2
    - bitsandbytes==0.43.0
    - peft==0.10.0
    - xformers==0.0.23
    - triton==2.1.0
    - lion-pytorch
    - prodigyopt
    - schedulefree

  run:
    - pip install dadaptation

train: "train.py:train"
predict: "predict.py:Predictor"
```

### train.py (исправленные Input)
```python
from cog import BaseModel, Input, Path

def train(
    input_images: Path = Input(description="ZIP archive with training images"),

    # НЕ использовать choices=[]!
    base_model: str = Input(
        description="Base SDXL model: pony, illustrious, noobai-eps, noobai-vpred, animagine, sdxl, or custom",
        default="illustrious"
    ),

    resolution: str = Input(
        description="Training resolution: 512, 768, 1024",
        default="1024"
    ),

    # ... остальные параметры
) -> Path:
    # Training logic
    pass
```

---

## Итоговая таблица проблем

| # | Фаза | Проблема | Решение | Время |
|---|------|----------|---------|-------|
| 1 | WSL | I/O error | Переустановка Ubuntu | 30 мин |
| 2 | WSL | Cog не найден | Установка в WSL | 10 мин |
| 3 | WSL | Docker не найден | Включить WSL Integration | 5 мин |
| 4 | Docker | Exit code 137 (OOM) | Увеличить память WSL | 20 мин |
| 5 | Docker | Диск C: переполнен | Попытка переноса | 1 час |
| 6 | Docker | Docker Desktop зависает | Отказ от локальной сборки | - |
| 7 | GitHub | Pending часами | ubuntu-latest-4-cores → ubuntu-latest | 2 часа ожидания |
| 8 | GitHub | ImportError cached_download | Пиннить huggingface_hub==0.22.2 | 30 мин |
| 9 | GitHub | KeyError enum | Убрать choices из Input() | 1 час |
| 10 | GitHub | No space left | free-disk-space action | Превентивно |
| 11 | Replicate | Token не настроен | Добавить в GitHub Secrets | 5 мин |
| 12 | Replicate | Model not found | Создать пустую модель | 5 мин |

**Общее время на решение проблем:** ~5-6 часов

---

## Ключевые уроки

### 1. Локальная сборка ML Docker образов на Windows - плохая идея
- WSL имеет ограничения памяти
- Docker Desktop ненадёжен с большими образами
- GitHub Actions бесплатен и надёжен

### 2. Пиннинг версий ML библиотек обязателен
```yaml
# Плохо:
huggingface_hub>=0.19.0

# Хорошо:
huggingface_hub==0.22.2
```

### 3. Cog (Pydantic v1) не поддерживает choices в Input
Переносить варианты в description.

### 4. GitHub бесплатные runners
Использовать только `ubuntu-latest`, `macos-latest`, `windows-latest`.

### 5. Очистка диска в CI обязательна для ML образов
Всегда добавлять `jlumbroso/free-disk-space` первым шагом.

---

## Ссылки

- **Репозиторий:** https://github.com/murapolo/sdxl-train-lora
- **Replicate модель:** https://replicate.com/murapolo/sdxl-train-lora
- **GitHub Actions:** https://github.com/murapolo/sdxl-train-lora/actions

### Документация
- [Replicate: Push using GitHub Actions](https://replicate.com/docs/guides/build/push-a-model-using-github-actions)
- [GitHub: replicate/setup-cog](https://github.com/replicate/setup-cog)
- [Cog documentation](https://cog.run/)
- [GitHub Actions runners](https://docs.github.com/en/actions/using-github-hosted-runners/about-github-hosted-runners)
- [WSL configuration](https://learn.microsoft.com/en-us/windows/wsl/wsl-config)

---

## Чек-лист для будущих деплоев

### Перед началом
- [ ] Создать пустую модель на Replicate
- [ ] Получить REPLICATE_API_TOKEN
- [ ] Создать GitHub репозиторий

### Подготовка кода
- [ ] Пиннить все версии в cog.yaml
- [ ] Убрать `choices` из всех `Input()`
- [ ] Протестировать код локально (без Docker)

### GitHub настройка
- [ ] Добавить `REPLICATE_API_TOKEN` в Secrets
- [ ] Использовать `ubuntu-latest` runner
- [ ] Добавить `free-disk-space` action

### После деплоя
- [ ] Проверить модель на Replicate
- [ ] Запустить тестовую тренировку
- [ ] Проверить логи на ошибки
