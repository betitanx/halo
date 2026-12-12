"""Document-level evidence assignment using pinned, bilingual upstream text."""
import hashlib
import html
import json
import random
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# We author the paraphrase. Both original strings are retained in the source snapshot.
DEFINITIONS = {
    'openrefine': """
core-index/no-proj|starting the first project|criar o primeiro projeto
core-index-lang/page-reload|refreshing the page to apply a change|recarregar a página para aplicar uma mudança
core-views/cannot-same|the notes column having to differ from the key and value columns|a coluna de notas precisar ser diferente das colunas de chave e valor
core-views/choose-reconciliation-service-alert|choosing a reconciliation service before proceeding|escolher primeiro um serviço de reconciliação
core-views/finding-info1|inserting a replacement after every character|inserir o texto de substituição após cada caractere
core-index-parser/parse-references|extracting references into extra columns|extrair referências em colunas extras
core-index-parser/invalid-wikitext|the parser being unable to read a wiki table|o analisador não conseguir ler uma tabela wiki
core-index-parser/trim|removing spaces at the edges of cell text|remover espaços nas bordas do texto das células
core-index-parser/click-xml|clicking the element corresponding to the first XML record|clicar no elemento correspondente ao primeiro registro XML
core-index-open/edit-tags-desc|the characters that separate project tags|os caracteres que separam as etiquetas de um projeto
core-views/column-join-field-separator-advice|joining columns without a separator|unir colunas sem separador
core-views/use-values-as-identifiers2|using the cell values themselves as identifiers|usar os próprios valores das células como identificadores
core-index-parser/include-raw-templates|including images and templates as raw wiki markup|incluir imagens e modelos como marcação wiki bruta
core-index-parser/blank-spanning-cells|padding merged cells with null values|preencher com nulos as células que abrangem várias linhas ou colunas
core-views/column-join-replace-nulls-advice|substituting empty strings for null values|substituir valores nulos por textos vazios
core-views/finding-info2|searching with regular expressions|fazer buscas com expressões regulares
""", 'jitsi': """
addPeople.countryReminder|including a country code for calls outside the United States|incluir o código do país para ligações fora dos Estados Unidos
calendarSync.permissionMessage|permission needed to see scheduled meetings|a permissão necessária para ver reuniões agendadas
chat.noMessagesMessage|a chat in which no one has posted yet|um bate-papo em que ninguém escreveu ainda
calendarSync.noEvents|the absence of upcoming calendar events|a ausência de próximos eventos no calendário
dialog.alreadySharedVideoMsg|a limit of one shared video at a time|o limite de um vídeo compartilhado por vez
dialog.cameraTimeoutError|time running out during camera startup|o tempo se esgotar durante a inicialização da câmera
deviceError.microphonePermission|a failure to obtain access to the microphone|uma falha ao obter acesso ao microfone
dialog.cameraUnsupportedResolutionError|the requested resolution being unsupported by the camera|a câmera não aceitar a resolução solicitada
""", 'excalidraw': """
alerts.clearReset|erasing everything on the canvas|apagar tudo na tela de desenho
alerts.couldNotCreateShareableLinkTooBig|the size of a scene preventing link creation|o tamanho da cena impedir a criação do link
alerts.loadSceneOverridePrompt|an external drawing replacing current content|um desenho externo substituir o conteúdo atual
alerts.collabOfflineWarning|changes being unsaved because the connection is offline|alterações ficarem sem salvar por falta de internet
alerts.invalidEncryptionKey|a key length required for live collaboration|o comprimento da chave necessário para colaborar ao vivo
errors.svgImageInsertError|invalid SVG markup|uma marcação SVG inválida
errors.libraryElementTypeError.embeddable|a restriction on adding embeddable elements to the library|uma restrição à inclusão de elementos incorporáveis na biblioteca
elementLink.notFound|an object linked on the canvas being missing|a ausência de um objeto vinculado na tela
"""}

def flatten(obj, prefix=''):
    for k,v in obj.items():
        if isinstance(v,dict):
            yield from flatten(v, prefix+k+'.')
        elif isinstance(v,str):
            yield prefix+k, html.unescape(v).strip()

def natural_rows(tag,make):
    manifest=json.loads((ROOT/'fontes/sources.json').read_text())[tag]
    source=[]
    for lang in ('en','pt-BR'):
        p=ROOT/'fontes'/f'{tag}-{lang}.json'
        assert hashlib.sha256(p.read_bytes()).hexdigest()==manifest[lang]['sha256']
        source.append(dict(flatten(json.loads(p.read_bytes()))))
    ds=[line.split('|') for line in DEFINITIONS[tag].strip().splitlines()]
    choices=list(combinations(range(len(ds)),2))
    rng=random.Random('c4/evidence/source-pairs/'+tag); rng.shuffle(choices)
    if tag=='openrefine':choices=choices[:96]
    for i,(a,b) in enumerate(choices):
        if rng.randrange(2):a,b=b,a
        c,d=rng.sample([j for j in range(len(ds)) if j not in (a,b)],2)
        for l,(lang,lookups) in enumerate(zip(('en','pt-BR'),source)):
            keya,keyb=ds[a][0],ds[b][0]
            state=(f'1. {lookups[keya]}\n2. {lookups[keyb]}')
            for j in (a,b,c,d):
                note=ds[j][1+l]
                question=(f'Which message explicitly mentions {note}?' if l==0 else f'Qual mensagem menciona explicitamente o seguinte tema: {note}?')
                ans=(0 if j==a else 1 if j==b else 2)
                opts=(('First message','Second message','Neither message'),('Primeira mensagem','Segunda mensagem','Nenhuma das duas'))[l]
                yield make('evidence',tag,i,j,lang,state,question,opts,ans,
                      {'project':tag,'keys':[keya,keyb], 'queried_key':ds[j][0], 'upstream':tag})
