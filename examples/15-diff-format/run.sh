#!/usr/bin/env bash
# Поячеечный diff-формат (`docs/reference/diff-format.md`): JSON-массив
# {"id","lb","val"} вместо колоночного {header: [values]}. `ds load`/`ds
# upload` различают их автоматически по форме JSON -- никакого отдельного
# флага. Показываем именно то, ради чего формат появился: после полной
# загрузки правим ОДНУ ячейку (email клиента 1) через diff.json -- остальные
# показатели (phone клиента 1, весь клиент 2) новой транзакции не получают
# вовсе, в отличие от колоночного формата, где "задетая" строка уехала бы по
# всем своим столбцам целиком (см. journal.txt: у phone/customer_id=2 остался
# исходный `dt`/`cnt` первой загрузки).
# Использование:  bash run.sh [WORKDIR]   (env DS — переопределение команды)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
WORK="${1:-$(mktemp -d)}"
DB="$WORK/data.db"
DS="${DS:-python3 -m src.cli.commands}"
SRC="$HERE/sources/CRM"

cd "$REPO"
export PYTHONPATH="$REPO"
echo "workdir: $WORK" >&2

echo "--- ds load: полная (колоночная) загрузка -- два клиента, email+phone ---"
$DS --db "$DB" load "$SRC" "$HERE/full.json" --dt 1704067200

echo "--- ds load: diff-формат (JSON-массив) -- меняем только email клиента 1 ---"
$DS --db "$DB" load "$SRC" "$HERE/diff.json" --dt 1704153600

echo "--- ds get: email клиента 1 обновлён, phone/клиент 2 не тронуты ---"
$DS --db "$DB" get --dt 1704153600 --src CRM
