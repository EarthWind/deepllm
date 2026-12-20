"""BPE · run with Python 3. Use --svg-only for vector sources, --wechat for covers, --preview for an index."""
from pathlib import Path
from lib import *

NAMES = ['00-cover', '01-compression', '02-counts', '03-encoding', '04-joint', '05-costs', '06-results', '07-bytes']
WHITE = '#FFFFFF'
LIGHT = {BLUE: BLUE_LL, GREEN: GREEN_LL, ORANGE: ORANGE_LL, MUTED: PANEL, INK: WHITE}
P = []


def add(*items):
    P.extend(items)


def begin(i, topic, title, sub):
    add(header(title, sub, i, f'{i:02d}  ·  {topic}'))


def node(x, y, w, h, s, col=BLUE, size=16, sub=None):
    return box(x, y, w, h, s, size, LIGHT[col], col, 1.5, 8,
               color=col, weight=700, sub=sub, sub_size=13)


def note(x, y, w, s, col=BLUE, h=48, size=15):
    return box(x, y, w, h, s, size, LIGHT[col], mix(WHITE, col, .19),
               1, 7, color=INK, weight=500)


def table(x, y, widths, rows, rh=38, size=15, highlight=-1):
    for i, row in enumerate(rows):
        yy = y + i * rh
        if i in (0, highlight):
            add(rect(x, yy, sum(widths), rh, PANEL2 if not i else BLUE_LL, 'none', 0, 3))
        else:
            add(line(x, yy+rh, x+sum(widths), yy+rh, LINE, .8))
        for j, (w, val) in enumerate(zip(widths, row)):
            xx = x + sum(widths[:j])
            col = BLUE if i == highlight else MUTED if i == 0 else INK
            add(ctext(xx + (10 if j == 0 else w/2), yy+rh/2, str(val), size-1 if not i else size,
                      anchor='start' if not j else 'middle', fill=col,
                      weight=700 if i in (0, highlight) or not j else 500))


# Read the teaching example directly, so numbering and tie-breaking agree.
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'code'))
from bpe_minimal import FIG1, WORDS, learn, trace


def strip(x, y, symbols, width=62, hot=(), active=ORANGE, base=BLUE, h=52):
    for i,s in enumerate(symbols):
        add(node(x+i*width,y,width-8,h,s,active if i in hot else base,22))


def panel(x,y,w,h,title,sub=''):
    add(rect(x,y,w,h,WHITE,LINE,1.4,12),text(x+24,y+39,title,21,INK,700))
    if sub:
        add(text(x+24,y+73,sub,17,MUTED))


def takeaway(y, items, bottom=842):
    w=(1480-18*(len(items)-1))/len(items)
    for i,(head,main,desc) in enumerate(items):
        x=60+i*(w+18)
        col=[BLUE,GREEN,ORANGE,BLUE][i]
        add(rect(x,y,w,bottom-y,PANEL,LINE,1.3,10),rect(x,y,5,bottom-y,col,'none',0,2),
            text(x+22,y+37,head,18,col,700),text(x+22,y+87,main,23,INK,700),
            text(x+22,y+128,desc,17,MUTED,lh=1.65))


def tree(x,y):
    # Six input characters, four binary merges. Each cell spans its leaves.
    def fork(a,b,c,top,bot,n):
        mid=(top+bot)/2
        add(path(f'M{a} {top} V{mid} H{b} V{top}',MUTED,2),
            arrow(c,mid,c,bot-3,GREEN,2.4),step_badge(c+26,mid+19,n,ORANGE,12))
    strip(x,y,'lower·',98,h=56)
    for a,b,c,r,n,label in [(4,5,4.5,0,1,'r·'),(0,1,.5,0,2,'lo'),(.5,2,1,1,3,'low'),(3,4.5,4,1,4,'er·')]:
        X=lambda k:x+45+k*98
        yy=y+145*r
        fork(X(a),X(b),X(c),yy+56,yy+145,n)
        w=188 if r==0 else 286
        add(node(X(c)-w/2,yy+145,w,56,label,GREEN,24))
    for a in [2,3]:
        add(line(X(a),y+56,X(a),y+201,MUTED,2))


def cover():
    add(text(60,84,'论文方法图解  ·  共 8 张',18,MUTED,700),text(60,149,'BPE  ·  Byte Pair Encoding',44,INK,800),
        text(60,201,['Neural Machine Translation of Rare Words','with Subword Units'],25,INK,700),
        text(60,282,'词表里没有 lower，模型怎样把它拼出来？',22,BLUE,700),
        text(60,319,'Rico Sennrich、Barry Haddow、Alexandra Birch   ·   Edinburgh   ·   ACL 2016',16,MUTED),
        rect(60,351,679,169,PANEL,LINE,1.3,12),text(84,389,'一句话',18,INK,700),
        text(84,429,['训练时按词频统计相邻符号，把常见组合存成**有顺序的规则**。',
                     '遇到新词时，沿用这些规则合并已知字符。这样，即使词表大小',
                     '固定，模型仍有机会用熟悉的片段拼出新词。'],18,lh=1.65),
        text(60,571,'目录',18,INK,700))
    for i,s in enumerate(['从文件压缩到子词','相邻对怎样计数','新词如何编码','两种语言共享规则','词表和序列长度','低频词与未见词','从字符到字节']):
        add(text(60+(i%2)*338,611+(i//2)*30,f'0{i+1}   '+s,17))
    panel(780,60,760,640,'图 1  ·  四条规则拼出一个生词','橙色编号表示规则顺序，绿色框表示合并后的符号。')
    tree(868,202)
    add(note(816,594,688,'low  +  er·     →     lower       · 表示词尾，拼回单词时去掉。',GREEN,65,19))
    for i,(val,lab) in enumerate([('36.8 → 41.8','英译德  ·  低频词 F1（%）'),('26.5 → 29.7','英译俄  ·  低频词 F1（%）'),('36.8 → 33.6','英译德  ·  未见词 F1（%）'),('6.6 → 18.3','英译俄  ·  未见词 F1（%）')]):
        x=60+i*374
        add(box(x,734,358,108,val,28,PANEL,LINE,1.3,10,ORANGE if i==2 else BLUE,750,sub=lab,sub_size=17))
    add(text(1538,721,'表 2、3  ·  WDict → BPE-J90k  ·  八模型集成',15,MUTED,anchor='end'))


def compression():
    begin(1,'方法总览','从压缩文件到翻译生词，保留下来的是哪一步？','Gage（1994）示例与 ACL §3.2。左右都合并相邻符号，保存和使用规则的方式不同。')
    panel(60,176,731,458,'① 文件压缩  ·  一个数据块一张替换表','原文的九字符示意，X 和 Y 是块中未使用的字节。')
    for i,(s,hot,t) in enumerate([('ABABCABCD',[0,1,2,3,5,6],'输入'),('XXCXCD',[1,2,3,4],'AB → X'),('XYYD',[],'XC → Y')]):
        y=289+i*97
        add(text(87,y+33,t,19,INK,700))
        strip(218,y,s,58,hot,base=GREEN if i==2 else BLUE)
        if i<2: add(arrow(243,y+57,243,y+89,MUTED,2))
    add(note(86,559,680,'XYYD  展开为  X XC XC D，再展开 X。还要保存替换表。',GREEN,53,17))
    panel(809,176,731,458,'② 子词分词  ·  整份训练集学一套规则','不跨词边界。学好后，训练集和新输入都按同一份规则编码。')
    for j,(lab,s,col) in enumerate([('训练语料','统计词内相邻对，词频越高贡献越大',BLUE),('有序规则','先合 l 和 o，再合 lo 和 w',ORANGE),('新词编码','在 lower 中复用 low，保留词尾信息',GREEN)]):
        y=281+j*99
        add(node(836,y,149,61,lab,col,19),arrow(985,y+30,1030,y+30,col,2),
            box(1035,y,475,61,s,18,PANEL,LINE))
        if j<2: add(arrow(911,y+61,911,y+95,MUTED,2))
    add(note(835,559,679,'模型学习的是片段之间的翻译关系。合并规则只决定边界。',BLUE,53,17))
    takeaway(655,[('共同操作','选高频对，合成一个符号','新符号可以参加下一轮合并。'),('压缩要算总字节数','9 → 6 → 4 是数据部分','示例没计表头，不能据此算文件压缩率。'),('分词要算两笔账','词表占多少行？句子有多长？','常用片段越长，模型通常要读的步数越少。')])


def counts():
    begin(2,'训练  ·  算法 1','为什么 e 和 s 只在两个词里相邻，却能得到 9 票？','原文算法 1 的四个词。· 代表独立的 </w>。并列时按下表从上到下、从左到右取第一次遇见的符号对。')
    panel(60,176,785,466,'① 词典只扫四行，每个位置加上整行词频','橙色标出第一轮选中的相邻对。一个词里有多处匹配，就逐处计数。')
    for i,(word,f) in enumerate(WORDS.items()):
        y=280+i*76
        add(text(89,y+36,word,21,INK,700),text(211,y+36,'× '+str(f),20,BLUE,750))
        strip(288,y,word+'·',74,[3,4] if i>=2 else [])
    add(text(88,615,'e 与 s 相邻的次数',18,MUTED),text(290,615,'6 × 1   +   3 × 1   =   9',22,ORANGE,700))
    panel(864,176,676,466,'② 同分的候选有三对','第 1 轮统计。合并后要更新相邻关系。')
    for i,(label,n) in enumerate([('e  +  s',9),('s  +  t',9),('t  +  ·',9),('w  +  e',8),('l  +  o',7),('o  +  w',7)]):
        y=271+i*41
        add(text(894,y+21,label,19,INK,600),hbar(1032,y,455,26,n/10,ORANGE if not i else BLUE,str(n),19))
    add(line(888,523,1513,523,LINE),text(888,560,'首轮后',18,MUTED),text(1032,560,'n   e   w   es   t   ·',23,INK,700),
        text(888,610,'下一轮',18,MUTED),text(1032,610,'es  +  t    →    est',22,GREEN,700))
    takeaway(661,[('前三轮合并','es   →   est   →   est·','共同的词尾在 9 个词次里逐步缩短。'),('含词尾标记的符号总数','95   →   86   →   77   →   68','前三轮各减少 9 个位置。'),('重叠时要另算','a a a   →   aa a','相邻对有两处，实际只能合一次。')])


def encoding():
    begin(3,'推理  ·  图 1','碰到没见过的 lower，先合哪一对？','图 1 的训练词为 low、lowest、newer、wider。这里只应用论文给出的四条规则，与算法 1 的词典分开。')
    panel(60,178,915,662,'① 每一步都选当前可用、序号最小的规则','橙色框标出这一步刚生成的符号。中点是词尾标记。')
    for i,state in enumerate(trace('lower',FIG1)):
        y=286+89*i
        label='输入  lower' if not i else '  +  '.join(FIG1[i-1])
        add(step_badge(109,y+25,i,BLUE if not i else GREEN,17),text(156,y+34,label,22,INK,600))
        strip(327,y,state,102,[] if not i else [state.index(''.join(FIG1[i-1]))])
        if i<4: add(arrow(109,y+48,109,y+66,MUTED,2))
    add(note(86,740,863,'输出两个片段  low  和  er·。去掉词尾标记，正好拼回 lower。',GREEN,68,20))
    panel(994,178,546,383,'② 规则有冲突时，顺序决定切法','教学反例。两个候选都要使用中间的 b。')
    strip(1133,283,'abc',95,[1])
    for j,(label,s,col) in enumerate([('b + c 排在前面',['a','bc'],BLUE),('a + b 排在前面',['ab','c'],GREEN)]):
        y=386+79*j
        add(text(1021,y+34,label,18,INK,600),arrow(1194,y+25,1270,y+25,col,2))
        strip(1303,y,s,94,base=col)
    panel(994,580,546,260,'③ 有序合并表与模型词表')
    add(text(1020,664,['合并表决定**怎样切**。模型词表决定切出来的','每一段**能否查到向量**。两张表可能不同。'],19,lh=1.8),
        note(1020,744,494,'有序规则固定后，新句子不再投票。',ORANGE,67,18))
def joint():
    begin(4,'联合 BPE','同一个姓，两边切得更像，音译就更容易学吗？','§3.2、§5.2、表 5。俄语一侧用论文括号中的拉丁字母转写展示，竖线表示边界。')
    panel(60,175,1480,221,'① 学习时把两种拼写放到一起，应用时回到各自的文字系统')
    for x,y,label in [(91,248,'英语词表'),(91,319,'俄语词表')]:
        add(node(x,y,190,50,label,BLUE,18))
    add(node(360,319,210,50,'ISO-9 转写',ORANGE,18),arrow(281,344,355,344,ORANGE,2),
        poly_arrow([(281,273),(618,273),(618,288),(682,288)],BLUE,2),
        poly_arrow([(570,344),(618,344),(618,329),(682,329)],BLUE,2),
        node(687,260,303,98,'拼接后学习一套规则',GREEN,20),
        poly_arrow([(990,288),(1072,288),(1072,273),(1140,273)],GREEN,2),
        poly_arrow([(990,329),(1072,329),(1072,344),(1140,344)],GREEN,2),
        node(1145,248,358,50,'保留拉丁字母规则',BLUE,18),
        node(1145,319,358,50,'转回西里尔字母规则',ORANGE,18))
    for i,(word,rows,msg) in enumerate([
        ('Mirzayeva',[('独立','Mirz | ayeva','Mir | za | eva'),('联合','Mir | za | yeva','Mir | za | eva')],'两种都译对了。边界一致并非成功的必要条件。'),
        ('rakfisk',[('独立','rak | f | isk','pra | f | isk'),('联合','rak | f | isk','rak | f | iska')],'参考为 rakfiska。独立模型把开头的 rak 译成了 pra。')]):
        x=60+i*750
        panel(x,415,730,288,('② 人名  ·  ','③ 食物名  ·  ')[i]+word)
        table(x+24,480,[114,275,293],[['学习方式','英语切分','俄语输出（转写）'],*rows],47,19,2)
        add(text(x+25,666,msg,18,INK,500))
    add(note(60,724,1480,'俄语语料中也有拉丁字母，所以两套文字的规则都要用。联合学习共享切分依据，翻译模型仍要自己学会音译。',BLUE,111,21))


def costs():
    begin(5,'表示的代价','把词表从 175 万种缩到 6.3 万种，句子要多读几步？','表 1  ·  德语训练语料。左图看全部符号出现次数，右表看不同符号数与开发集 newstest2013 的未知位置数。')
    panel(60,176,813,457,'① 训练序列总长度（百万个符号）','条形从零开始。蓝色为独立 BPE，绿色为联合 BPE。')
    rows=[('整词',100,'1,750,000','1,079'),('单字符',550,'3,000','0'),('字符二元组',306,'20,000','34'),('独立 BPE',112,'63,000','0'),('联合 BPE',111,'82,000','32')]
    for n in range(0,501,100):
        x=236+n
        add(line(x,303,x,597,LINE,1,'4 5'),ctext(x,283,str(n),16,fill=MUTED))
    for i,(lab,n,_,_) in enumerate(rows):
        y=316+i*60
        add(text(86,y+24,lab,18,INK,600),hbar(236,y,550,31,n/550,[FAINT,FAINT,FAINT,BLUE,GREEN][i],str(n),18))
    panel(891,176,649,457,'② 同一个切法，数两种东西','types 看训练集有哪些片段，UNK 看开发集缺几个位置。')
    table(915,288,[209,207,185],[['切法','训练 types','开发 UNK']]+[[a,b,c] for a,_,b,c in rows],51,19,4)
    takeaway(655,[('相对整词  ·  由表 1 计算','112 ÷ 100  =  1.12 倍','训练序列约长 12%，不同符号少约 96.4%。'),('相对单字符','112 ÷ 550  ≈  20.4%','同样的文本，只需约五分之一的位置。'),('联合学习的例外','开发集还有 32 个未知位置','部分片段可能仅在英语训练文本中出现。')])


def results():
    begin(6,'翻译结果','低频词两边都提高，未见词却走向两个方向','表 2、3  ·  newstest2015，八模型集成。低频指训练词频排名前 5 万之外，未见指训练文本没有出现过。')
    for i,(lang,data) in enumerate([('英译德',[(36.8,41.8),(36.8,33.6)]),('英译俄',[(26.5,29.7),(6.6,18.3)])]):
        x=60+750*i
        panel(x,178,730,383,lang+'  ·  词级 unigram F1（%）')
        for j,(label,col) in enumerate([('WDict',FAINT),('BPE-J90k',BLUE)]):
            add(rect(x+424+j*133,202,28,16,col,'none',0,3),text(x+462+j*133,217,label,16,INK,600))
        for k in range(6):
            xx=x+153+k*100
            add(ctext(xx,258,str(k*10),16,fill=MUTED),line(xx,276,xx,507,LINE,1,'4 5'))
        for j,(a,b) in enumerate(data):
            y=294+j*121
            add(text(x+26,y+24,['低频词','未见词'][j],19,INK,700),
                text(x+26,y+62,f'{b-a:+.1f} 点',18,GREEN if b>a else ORANGE,700),
                hbar(x+153,y,500,30,a/50,FAINT,str(a),19),hbar(x+153,y+39,500,30,b/50,BLUE,str(b),19))
    panel(60,580,853,263,'③ 整体 BLEU  ·  四个系统放在一起看')
    table(84,648,[128,150,155,172,200],[['方向','WDict','C2-50k','BPE-60k','BPE-J90k'],['英译德','24.2','25.3','24.5','24.7'],['英译俄','22.8','24.1','23.6','24.1']],53,19)
    panel(932,580,608,263,'④ 为什么英语人名可以拉开差距？')
    add(text(959,664,['德语常能照抄人名。WDict 在未见词上的精确率','达 60.6%，联合 BPE 为 38.6%。','俄语通常需要音译，照抄失去优势。联合 BPE','把未见词召回率从 5.2% 提到 15.6%。'],19,lh=1.8))


def byte_view():
    begin(7,'从字符到字节','一个「你」字，分词前有几个起始单位？','ACL §3.2 与 GPT-2 §2.2。下面用 UTF-8 做教学示意，不预测特定模型的最终 token 数。')
    panel(60,177,942,461,'① 同一个字符，两种起点','先确定输入单位，再查询合并规则。下图假设输入已落在一个允许合并的片段内。')
    add(node(101,355,146,124,'你',INK,50),
        poly_arrow([(247,417),(305,417),(305,321),(378,321)],BLUE,2.5),
        poly_arrow([(247,417),(305,417),(305,513),(378,513)],GREEN,2.5),
        node(385,285,211,72,'字符级起点',BLUE,21),node(385,477,211,72,'字节级起点',GREEN,21),
        arrow(596,321,650,321,BLUE,2),arrow(596,513,650,513,GREEN,2),
        node(658,285,296,72,'U+4F60',BLUE,24),
        text(658,401,'1 个码点，须有相应字符。',18,MUTED),
        text(658,595,'3 个字节，均在 256 个值内。',18,MUTED))
    strip(658,477,['E4','BD','A0'],102,base=GREEN,h=72)
    panel(1020,177,520,461,'② 为什么单个 token 可能读不出来？')
    add(text(1046,267,['假设规则只把前两个字节合在一起。','此时两块都不是完整的 UTF-8 字符。'],18,lh=1.8),
        node(1070,350,208,60,'E4 BD',ORANGE,22),node(1311,350,181,60,'A0',ORANGE,22),
        path('M1174 410 V448 H1401 V410',MUTED,2),arrow(1288,448,1288,477,MUTED,2),
        node(1070,481,422,65,'E4 BD A0   →   你',GREEN,22),
        text(1046,598,'先拼字节，再把完整字节串解码成文本。',18,INK,600))
    takeaway(657,[('Gage  ·  1994','块内寻找空闲字节','输出压缩数据和该块的替换表。'),('子词 BPE  ·  2015 首发','词内从字符起步','未知字符与稀有片段仍需处理。'),('GPT-2  ·  2019','用 256 种字节作为基础','实际切分还取决于预切分和有序规则。')])


def wechat_cover():
    dest=Path(__file__).resolve().parents[2]/'wechat'/'src'
    dest.mkdir(exist_ok=True,parents=True)
    navy='#1f4e9e'
    art=['<svg xmlns="http://www.w3.org/2000/svg" width="1536" height="1024" viewBox="0 0 1536 1024">',
         rect(0,0,1536,1024,WHITE,'none',0,0),
         rect(532,288,213,128,navy,'none',0,24),rect(791,288,213,128,ORANGE,'none',0,24),
         path('M639 445 V466 Q639 492 665 492 H871 Q897 492 897 466 V445',navy,16),
         path('M768 492 V546 M740 521 L768 549 L796 521',navy,16),
         rect(532,584,472,158,navy,'none',0,24),
         ctext(768,660,'BPE',110,fill=WHITE,weight=800),'</svg>']
    svg=dest/'cover.svg'
    svg.write_text(''.join(art),encoding='utf-8')
    if '--svg-only' not in sys.argv:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            png=str(Path(tmp)/'cover.png')
            raster(str(svg),png,1536,1024)
            crop=Path.home()/'.codex/skills/wechat-article/scripts/make_cover.py'
            subprocess.run([sys.executable,str(crop),png,str(dest.parent)],check=True)


def preview():
    from PIL import Image
    dest = Path(__file__).resolve().parents[1]
    sheet = Image.new("RGB", (1932, 2196), "#CBD5E1")
    for i, name in enumerate(NAMES):
        with Image.open(dest / f"{name}.png") as im:
            sheet.paste(im.resize((960, 540), Image.Resampling.LANCZOS),
                        (972 * (i % 2), 552 * (i // 2)))
    sheet.save(dest / "preview.png")


if __name__ == '__main__':
    for i,draw in enumerate([cover,compression,counts,encoding,joint,costs,results,byte_view]):
        P.clear()
        draw()
        add(footer(i))
        render(NAMES[i],''.join(P))
    if '--wechat' in sys.argv:
        wechat_cover()
    if '--preview' in sys.argv and '--svg-only' not in sys.argv:
        preview()
