# Troubleshooting: Деплой SDXL LoRA Trainer на Replicate

## Проблемы и решения

---

### 1. WSL сломан (I/O error)

**Ошибка:**
```
execvpe(/bin/bash) failed: I/O error
```

**Причина:** Повреждение файловой системы WSL или конфликт после обновления Windows.

**Решение:** Полная переустановка Ubuntu в WSL:
```bash
wsl --unregister Ubuntu
wsl --install -d Ubuntu
```

**Примечание:** Это удалит все данные в Ubuntu WSL. Перед удалением сделайте бэкап важных файлов.

---

### 2. Cog не найден в WSL

**Ошибка:**
```
/usr/bin/bash: line 1: cog: command not found
```

**Причина:** Cog - это Linux-утилита, которая не работает напрямую в Windows CMD/PowerShell. Требуется установка внутри WSL.

**Решение:** Установить Cog внутри Ubuntu WSL:
```bash
sudo curl -o /usr/local/bin/cog -L https://github.com/replicate/cog/releases/latest/download/cog_linux_x86_64
sudo chmod +x /usr/local/bin/cog
```

**Проверка установки:**
```bash
cog --version
```

---

### 3. Docker не найден в WSL

**Ошибка:**
```
The command 'docker' could not be found in this WSL 2 distro.
We recommend to activate the WSL integration in Docker Desktop settings.
```

**Причина:** Docker Desktop не интегрирован с новой Ubuntu дистрибуцией.

**Решение:**
1. Открыть Docker Desktop
2. Settings → Resources → WSL Integration
3. Включить тумблер для "Ubuntu"
4. Apply & Restart

**Проверка:**
```bash
docker --version
docker ps
```

---

### 4. GitHub Actions висит в "Pending"

**Причина:** Использовался платный runner `ubuntu-latest-4-cores`, который недоступен на бесплатном плане GitHub.

**Как определить:** Workflow висит часами в статусе "Pending" / "Queued" без какого-либо прогресса.

**Решение:** Заменить на бесплатный `ubuntu-latest`:
```yaml
# Было:
runs-on: ubuntu-latest-4-cores

# Стало:
runs-on: ubuntu-latest
```

**Платные runners (НЕ использовать на бесплатном плане):**
- `ubuntu-latest-4-cores`
- `ubuntu-latest-8-cores`
- `ubuntu-latest-16-cores`
- `macos-latest-xlarge`
- и другие `-N-cores` варианты

---

### 5. ImportError: cannot import name 'cached_download' from 'huggingface_hub'

**Полная ошибка:**
```
ImportError: cannot import name 'cached_download' from 'huggingface_hub'
```

**Причина:** Несовместимость версий пакетов. Старый `diffusers==0.25.0` использовал функцию `cached_download`, которая была удалена в новых версиях `huggingface_hub`.

**Решение:** Обновить версии пакетов в `cog.yaml`:
```yaml
# Было:
- diffusers==0.25.0
- transformers==4.36.0
- accelerate==0.25.0
- huggingface_hub>=0.19.0

# Стало:
- diffusers==0.27.2
- transformers==4.40.0
- accelerate==0.29.0
- safetensors==0.4.3
- huggingface_hub==0.22.2  # ВАЖНО: пиннинг версии!
```

**Почему важен пиннинг `huggingface_hub`:**
- `>=0.19.0` может установить последнюю версию, где `cached_download` удалён
- `==0.22.2` гарантирует совместимость с `diffusers==0.27.2`

---

### 6. KeyError: <enum 'base_model'> при валидации схемы

**Полная ошибка:**
```
File "pydantic/schema.py", line 889, in pydantic.schema.field_singleton_schema
KeyError: <enum 'base_model'>
```

**Причина:** Cog использует Pydantic v1, который не может правильно сериализовать enum из параметра `choices` в OpenAPI схему.

**Решение:** Убрать параметр `choices` из `Input()` и перенести варианты в описание:
```python
# Было:
base_model: str = Input(
    description="Base SDXL model",
    choices=["pony", "illustrious", "noobai-eps", "noobai-vpred", "animagine", "sdxl", "custom"],
    default="illustrious"
)

# Стало:
base_model: str = Input(
    description="Base SDXL model: pony, illustrious, noobai-eps, noobai-vpred, animagine, sdxl, or custom",
    default="illustrious"
)
```

**Все параметры, требующие исправления:**
- `base_model`
- `resolution`
- `lr_scheduler`
- `lora_type`
- `optimizer`
- `precision`

---

### 7. Exit code 137 при локальной сборке Docker

**Ошибка:**
```
Exit code 137
```

**Причина:** Exit code 137 = SIGKILL (128 + 9). Процесс убит OOM Killer из-за нехватки памяти в WSL. Docker образы с CUDA + PyTorch занимают 10+ GB RAM при сборке.

**Решение:** Увеличить память WSL в `C:\Users\<username>\.wslconfig`:
```ini
[wsl2]
memory=32GB
processors=8
swap=32GB
```

После изменения перезапустить WSL:
```bash
wsl --shutdown
```

**Проверка настроек:**
```bash
# Внутри WSL
free -h
cat /proc/meminfo | grep MemTotal
```

---

### 8. Диск C: переполнен Docker образами

**Симптомы:**
```
Filesystem      Size  Used Avail Use% Mounted on
C:\             224G  222G  2.2G 100% /mnt/c
```

**Причина:** Docker Desktop по умолчанию хранит данные на системном диске C: в файле `ext4.vhdx`.

**Решение (вариант 1 - через Docker Desktop):**
1. Docker Desktop → Settings → Resources → Disk image location
2. Изменить путь на другой диск, например `O:\DockerData`
3. Apply & Restart

**Решение (вариант 2 - через экспорт/импорт WSL):**
```bash
wsl --export docker-desktop "O:\docker-desktop.tar"
wsl --unregister docker-desktop
wsl --import docker-desktop "O:\DockerData" "O:\docker-desktop.tar"
```

**Очистка Docker:**
```bash
docker system prune -a --volumes
```

---

### 9. Docker Desktop зависает при смене пути данных

**Симптомы:**
- Docker Desktop UI зависает
- Процесс перемещения не завершается
- Путь сбрасывается обратно на C:

**Причина:** Docker Desktop пытается переместить огромный файл `ext4.vhdx` (может быть 50+ GB) и не справляется.

**Решение:** Использовать GitHub Actions вместо локальной сборки. GitHub предоставляет мощные серверы с быстрым интернетом.

---

### 10. Недостаточно места на диске в GitHub Actions

**Ошибка:**
```
No space left on device
```

**Причина:** CUDA + PyTorch образы занимают 10+ GB, а GitHub runner имеет ограниченное место (~14GB свободно по умолчанию).

**Решение:** Добавить шаг очистки диска в workflow:
```yaml
- name: Free disk space
  uses: jlumbroso/free-disk-space@v1.3.1
  with:
    tool-cache: false
    docker-images: false
```

Это освобождает ~30GB места, удаляя:
- Android SDK
- .NET SDK
- Haskell
- Swift
- PHP
- PowerShell
- и другие предустановленные инструменты

---

### 11. Replicate API Token не настроен

**Ошибка:**
```
Error: REPLICATE_API_TOKEN is not set
```

**Решение:**
1. Получить токен на https://replicate.com/account/api-tokens
2. Добавить секрет в GitHub:
   - Settings → Secrets and variables → Actions → New repository secret
   - Name: `REPLICATE_API_TOKEN`
   - Value: `r8_...`

---

### 12. Модель не существует на Replicate

**Ошибка:**
```
Model 'username/model-name' not found
```

**Решение:**
1. Создать пустую модель на https://replicate.com/create
2. Username должен совпадать с вашим Replicate username
3. Имя модели должно совпадать с тем, что указано в `cog push`

---

## Финальная рабочая конфигурация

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

### Необходимые секреты в GitHub
- `REPLICATE_API_TOKEN` - API токен от Replicate

---

## Чек-лист перед деплоем

- [ ] Модель создана на Replicate (пустая)
- [ ] `REPLICATE_API_TOKEN` добавлен в GitHub Secrets
- [ ] `cog.yaml` использует совместимые версии пакетов
- [ ] Все `Input()` с `choices` заменены на описание в `description`
- [ ] Workflow использует `ubuntu-latest` (не платный runner)
- [ ] Добавлен шаг `free-disk-space`

---

## Ссылки

- [Replicate: Push a model using GitHub Actions](https://replicate.com/docs/guides/build/push-a-model-using-github-actions)
- [GitHub: replicate/setup-cog](https://github.com/replicate/setup-cog)
- [Cog documentation](https://cog.run/)
- [GitHub Actions runners](https://docs.github.com/en/actions/using-github-hosted-runners/about-github-hosted-runners)
