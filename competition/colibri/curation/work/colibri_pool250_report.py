"""Publish the Colibri data audit and source manifest after the cross-source scan."""
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "colibri-250-build"
USER = ROOT.parent / "outputs"
META = ROOT / "colibri-250-sources"


def read(path):
    return json.loads(path.read_text())


def revision(name):
    info = read(META / f"{name}.json")
    return info.get("revision", info.get("sha"))


def number(n):
    return f"{n:,}".replace(",", ".")


def millions(n):
    return f"{n / 1_000_000:,.2f}".replace(",", "_").replace(".", ",").replace("_", ".") + "M"


def main():
    old = read(ROOT / "colibri-250-base-measured.json")["lotes"]
    stats = {**old, **read(OUT / "contagem.json")["lotes"], **read(OUT / "graphsyn-contagem.json")["lotes"]}
    stats.update({key: read(OUT / f"{key}-contagem.json")["totais"] for key in ("multi", "taskmaster", "pile", "sn92")})
    audit = read(OUT / "auditoria.json")
    all_rows = (
        ("pile", "Procedural Pile", "Raciocínio causal e formal, estados, analogia, grafos e tabelas", "CC BY 4.0", "Train, opções verificáveis, nível ≥1, até 12M por tarefa, sem corpus externo", "licença publicada", "https://huggingface.co/datasets/reasoning-core/procedural-pile", revision("pile")),
        ("presto", "Google PRESTO", "Intenção e seleção de ações em seis línguas", "CC BY 4.0", "Treino v1, ações anotadas, um pedido normalizado por grupo", "licença publicada", "https://github.com/google-research-datasets/presto", "sha256:1fc671692cceb31fbda17e351e47f2cc52ee8779042f92dc26674cc0cca2167f"),
        ("hh", "Anthropic HH-RLHF", "Preferência humana com contexto", "MIT", "Três partições helpful de treino, pares com prefixo compartilhado, sem harmless", "licença publicada", "https://huggingface.co/datasets/Anthropic/hh-rlhf", revision("hh")),
        ("multi", "MultiEURLEX", "Classificação de atos oficiais com EuroVoc", "CC BY 4.0", "Treino, ato CELEX original, texto completo em EN ou PT-PT, até 28M, exclusões de terceiros a verificar", "escopo oficial UE", "https://huggingface.co/datasets/coastalcph/multi_eurlex", revision("multi")),
        ("vitaminc", "VitaminC", "Verificação e evidência insuficiente", "CC BY-SA 3.0", "Treino, página e revisão de Wikipédia com até seis casos, sem linhas FEVER", "preservar ShareAlike e créditos", "https://huggingface.co/datasets/tals/vitaminc", revision("vitaminc")),
        ("taskmaster", "Google Taskmaster", "Acompanhamento de diálogo anotado", "CC BY 4.0", "TM1 self-train, TM2 e TM3 com reserva de episódios, até duas categorias novas por diálogo", "licença publicada", "https://github.com/google-research-datasets/Taskmaster", read(META / "taskmaster-tree.json")["sha"]),
        ("wanli", "WANLI", "Implicação, contradição e indeterminação", "CC BY 4.0", "Treino, até três hipóteses por premissa", "licença publicada", "https://huggingface.co/datasets/alisawuffles/WANLI", revision("wanli")),
        ("drop", "DROP", "Decisões numéricas fundamentadas em texto", "CC BY-SA 4.0", "Treino, até três perguntas por passagem, quartetos de opções compartilhadas", "preservar ShareAlike e créditos", "https://huggingface.co/datasets/ucinlp/drop", revision("drop")),
        ("sn92", "SN92 Generalist", "Decisões operacionais, regras e comércio", "CC BY 4.0 / CC0 por linha", "Autoria por código, gabarito computado e idiomas verificados, sem derivações sem trilha", "recorte licenciado por registro", "https://huggingface.co/datasets/decisionmodels/sn92-generalist-train-v1/blob/main/LICENCES.md", revision("sn92")),
        ("graphsyn", "ToolMind GraphSyn", "Seleção da primeira ferramenta de uma trajetória", "Apache-2.0", "Somente graph_syn_datasets, até quatro por catálogo, sem open_datasets", "condicional a auditoria dos catálogos", "https://huggingface.co/datasets/Nanbeige/ToolMind", revision("graphsyn")),
        ("eikos", "Eikos Decisions", "Decisões nativas de escolha", "CC BY 4.0", "Somente casos originais de treino, excluir GSM8K e TAT-QA", "condicional a checar termos dos modelos de origem", f"https://huggingface.co/datasets/{read(META / 'eikos.json')['repo']}", revision("eikos")),
        ("glaive", "Glaive Function Calling v2", "Roteamento de ferramenta de primeiro turno", "Apache-2.0", "Original v2, catálogo com alternativas reais, grupo por assinatura de catálogo", "licença publicada e auditoria de catálogo pendente", "https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2", revision("glaive")),
    )
    checked = audit["lotes"]
    total = sum(d["tokens"] for d in checked.values())
    decisions = sum(d["decisoes"] for d in checked.values())
    conditional = sum(checked[key]["tokens"] for key in ("graphsyn", "eikos", "glaive"))
    sharealike = sum(checked[key]["tokens"] for key in ("drop", "vitaminc"))
    pending = max(0, 250_000_000 - (total - conditional))
    rows = []
    for key, name, family, licence, scope, status, url, commit in all_rows:
        stat = checked[key]
        path = OUT / "checked" / f"{key}.jsonl.gz"
        with path.open("rb") as source:
            artifact_hash = hashlib.file_digest(source, "sha256").hexdigest()
        rows.append({"fonte": name, "competencia": family, "licenca": licence, "status": status, "recorte": scope,
                     "url": url, "revisao": commit, "linhas_origem_lidas": stats[key]["lidas"],
                     "decisoes_candidatas": stat["decisoes"], "tokens_ate_512": stat.get("tokens_curtos", 0),
                     "tokens_513_a_2048": stat.get("tokens_medios", 0), "tokens_2049_a_4096": stat.get("tokens_longos", 0),
                     "tokens_uteis": stat["tokens"], "casos_removidos_por_reserva_na_auditoria_final": stat.get("colisao_reservas", 0),
                     "casos_removidos_por_estado_igual_na_auditoria_final": stat.get("duplicadas_no_corpus", 0),
                     "arquivo_local": f"../work/colibri-250-build/checked/{path.name}", "sha256_arquivo_local": artifact_hash})
    csv_path = USER / "colibri-pool-250m-manifesto.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    amounts = [sum(r[k] for r in rows) for k in ("tokens_ate_512", "tokens_513_a_2048", "tokens_2049_a_4096")]
    filtered_n = sum(r["casos_removidos_por_reserva_na_auditoria_final"] for r in rows)
    dup_n = sum(r["casos_removidos_por_estado_igual_na_auditoria_final"] for r in rows)
    table = [
        f"**{millions(total)} tokens materializados em {number(decisions)} decisões candidatas de {len(rows)} origens.** "
        f"O recorte com licença documentada e sem os três lotes ainda condicionais de modelos ou catálogos soma **{millions(total - conditional)}**. "
        f"Esse valor inclui **{millions(sharealike)}** sob ShareAlike. O recorte sem ShareAlike ou esses três lotes soma **{millions(total - conditional - sharealike)}**.",
        "",
        f"A diferença até 250M é de **{millions(pending)}** no recorte de licença mais claro. "
        f"A distribuição por comprimento foi **{millions(amounts[0])}** em até 512 tokens, **{millions(amounts[1])}** em 513–2.048 e **{millions(amounts[2])}** em 2.049–4.096. "
        f"O manifesto liga cada lote à revisão, às contagens e ao hash de integridade. [Manifesto por fonte]({csv_path.name})",
        "",
        "| Fonte | Decisões candidatas | Tokens úteis | Licença ou condição |",
        "|---|---:|---:|---|",
    ]
    table.extend(f"| [{r['fonte']}]({r['url']}) | {number(r['decisoes_candidatas'])} | {millions(r['tokens_uteis'])} | {r['licenca']} · {r['status']} |" for r in rows)
    table.extend(["", f"A auditoria final leu **{number(audit['reservas']['historico_textual'])}** registros textuais do histórico local, "
                  f"**{number(audit['reservas']['s1arena_publico'])}** casos públicos do S1-Arena e **{number(audit['reservas']['fixture_local'])}** itens da amostra local. "
                  f"Depois dos filtros de cada fonte, removeu mais **{number(filtered_n)}** candidatos por colisão com reservas e **{number(dup_n)}** por estado igual dentro da pool. "
                  "O tratamento de alternativas compartilhadas do DROP também descarta grupos incompletos.",
                  "", "Os arquivos de candidatos ficam no diretório local de trabalho indicado no manifesto. A contagem é de candidatos auditados até esta etapa. "
                  "O congelamento da pool oficial depende da checagem semântica e do Decision Index, além dos termos indicados para cada lote."])
    path = USER / "colibri-pool-250m.md"
    content = path.read_text()
    before, after = "<!-- MEDICAO:INICIO -->", "<!-- MEDICAO:FIM -->"
    head, tail = content.split(before, 1)
    end = tail.split(after, 1)[1]
    result = "\n".join(table)
    path.write_text(head + before + "\n\n" + result + "\n\n" + after + end)
    print(json.dumps({"tokens": total, "decisoes": decisions, "tokens_condicionais": conditional, "tokens_sharealike": sharealike,
                      "dif_250m": pending, "por_comprimento": amounts, "colisoes_reserva": filtered_n,
                      "duplicatas_finais": dup_n, "reservas": audit["reservas"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
