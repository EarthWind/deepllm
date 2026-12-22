"""ExAbs-JEPA · run with Python 3. Use --svg-only for vector sources, --wechat for covers, --preview for an index."""
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from lib import *

NAMES = ['00-cover', '01-loop', '02-petal', '03-am', '04-segments', '05-planning', '06-results', '07-controls']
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


sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'code'))
from exabs_jepa_minimal import ANCHORS, EFFECTS, HAZARDS, EDGES, PLANS, local, cdf, high


def chain(x, y, labels, widths, colors, gap=58, h=74):
    for j, (label, w, color) in enumerate(zip(labels, widths, colors)):
        if j:
            add(arrow(x-gap+8, y+h/2, x-8, y+h/2, MUTED, 2.6))
        add(node(x, y, w, h, label, color, 20))
        x += w+gap


def window(x, y, opened=False, ink=BLUE):
    """Two sliding panes and a handle, drawn in local coordinates."""
    dx = 64 if opened else 0
    add(rect(x,y,270,170,WHITE,ink,7,5),
        rect(x+132,y+9,129,152,PANEL,LINE,2,4),
        rect(x+9+dx,y+9,122,152,BLUE_LL,ink,5,3),
        line(x+26+dx,y+64,x+26+dx,y+107,ink,8),
        path(f'M{x+62+dx} {y+65} l28 -28 M{x+58+dx} {y+93} l52 -52',ink,4,opacity=.35))
    if opened:
        add(arrow(x+9,y+126,x+61,y+126,ORANGE,4))


def cover():
    add(text(60,80,'论文方法图解  ·  共 8 张',19,MUTED,700),
        text(60,151,'ExAbs-JEPA',53,INK,800),
        text(60,201,['Learning Execution-Aware Abstractions','for Hierarchical World Models'],26,INK,700),
        text(60,295,'机械臂想开窗，为什么先朝按钮伸手？',29,INK,700),
        text(60,339,'Junhao Chen 等  ·  arXiv 2612.07358v1  ·  2026',18,MUTED))
    panel(60,376,654,208,'一句话')
    add(text(84,460,['让底层控制器实际试一试，记录它多久能到达路标。','高层用这些记录学习怎样分段、怎样选第一个路标。','底层再对照路标要求的变化，挑出合适的动作。'],21,INK,500,lh=1.72))
    for i,s in enumerate(['01  训练与执行','02  PETAL 比较效果','03  AM 记录首次命中','04  轨迹怎样切分',
                          '05  两层怎样打分','06  仿真与实机','07  消融与边界']):
        add(text(61+i%3*231,628+i//3*32,s,17,INK,600))
    panel(744,60,796,635,'Button–Window  ·  任务示意','只提供最终目标图。解锁按钮必须先于推窗动作生效。')
    window(820,203)
    window(1195,203,True)
    add(arrow(1110,288,1176,288,GREEN,4),circle(835,458,27,ORANGE_LL,ORANGE,3),
        circle(835,458,16,ORANGE,ORANGE),path('M835 423 V396 H846 V312',ORANGE,3,arrow=True,dash='7 7'),
        text(883,467,'① 按下按钮',23,ORANGE,700),text(1220,467,'② 推到目标位置',23,BLUE,700),
        note(777,531,730,['解锁有效，位置误差 ≤ 3 cm','两项同时连续满足 5 步才算完成'],GREEN,121,23))
    for i,(num,lab) in enumerate([('31 → 36 / 40','困难迷宫  ·  HWM → ExAbs'),('0 → 13/60','按键开窗  ·  HWM → ExAbs'),
                                  ('71 → 109 / 200','逆流导航  ·  HWM → ExAbs'),('10 → 14 / 50','实机入篮  ·  HWM → ExAbs')]):
        x=60+375*i
        add(rect(x,723,355,115,PANEL,LINE,1.3),text(x+21,774,num,31,BLUE,800),text(x+21,812,lab,17,MUTED))


def loop():
    begin(1,'方法总览  ·  图 1、2，算法 G1','先把控制器定下来，再让它给高层出训练题','上下两层共用状态表示。底层预测器和视觉编码器适配后冻结，三阶段训练各自使用不同的监督。')
    panel(60,180,1480,237,'① 准备阶段  ·  从左向右依次训练','先看参考规划器怎样选择，再到环境里测量执行结果，最后用分好的轨迹训练高层。')
    chain(95,290,[['冻结规划器','候选与偏好'],['PETAL 蒸馏','学效果比较'],['固定路标尝试','命中或超时'],['AM 拟合与校准','估计完成概率'],['最优分段','训练高层 M、F_H']],[215,222,221,234,263],[MUTED,BLUE,ORANGE,GREEN,BLUE],63,95)
    panel(60,442,1480,395,'② 部署阶段  ·  冻结参数，反复更新计划','同一个执行器既为 AM 提供标签，也在部署时选择动作。每轮只下发高层计划的第一个路标。')
    chain(95,576,[['当前观测','目标观测'],['高层搜索','目标代价 + AM'],['首个路标 w','提出变化要求'],['局部搜索','锚点 + PETAL'],['执行前 k 步','取得新观测']],[215,245,220,240,235],[MUTED,GREEN,ORANGE,BLUE,INK],63,98)
    add(poly_arrow([(1381,679),(1381,773),(203,773),(203,683)],BLUE,3,r=16),
        ctext(790,742,'带着新观测和历史，两层一起重算',22,fill=BLUE,weight=700))


def petal():
    begin(2,'局部控制  ·  式 3–5，附录 D','两个终点离路标差不多，哪组动作更符合要求？','左侧示意共用起点和空间区域。右侧以四个假想候选演示尺度匹配，效果权重取 0.1，其他代价取零。')
    panel(60,176,724,458,'① PETAL 让两条分支共用一把尺','空间模型从起点和路标选区域。向量模型省略空间掩码。')
    for j,(lab,col,out) in enumerate([('路标 w',GREEN,'目标效果'),('预测终点',BLUE,'候选效果')]):
        y=296+125*j
        chain(86,y,[['同一起点 z',lab],'共享编码器 Φ',out],[158,185,143],[col,INK,col],57,85)
    add(path('M686 338 H730 V463 H686',ORANGE,2.5),circle(730,400,24,ORANGE_LL,ORANGE,2),
        ctext(730,400,'D',22,fill=ORANGE,weight=700),note(86,545,670,'D 衡量效果差异，A 衡量预测终点与路标的误差。',BLUE,59,19))
    panel(806,176,734,458,'② 教学算例  ·  代价越小越好','先把 D 换到 A 的尺度，再取加权和。蓝行是混合后最优项。')
    scores=local(ANCHORS,EFFECTS)
    table(831,284,[121,135,135,140,150],[['候选','锚点 A','原始 D','换算后 D','混合代价']]+
          [[name,f'{a:.2f}',f'{d:.2f}',f'{(s-.9*a)*10:.3f}',f'{s:.4f}'] for name,a,d,s in zip('甲乙丙丁',ANCHORS,EFFECTS,scores)],53,19,2)
    add(text(835,597,'只看锚点选甲，加入效果后选乙。',21,BLUE,700))
    takeaway(655,[('监督来自哪里','冻结规划器给候选分配权重',['学生模仿候选偏好和动作序列更新。','这里还没有执行环境动作。']),('为什么保留锚点','相似的动作方向可能落在不同位置',['锚点保留路标的位置约束。','效果项复用底层已经预测的终点。']),('Maze 参考设置','训练保留 500 个候选',['运行时只细评锚点误差最小的 128 个。','其他候选保留锚点项。'])])


def am():
    begin(3,'首次命中  ·  式 1，附录 B、J','等了三步还没到，第四步会怎样？','固定路标，允许根据反馈重新规划动作。每次尝试只记录首次完成时刻，或记录截至观测上限仍未完成。')
    panel(60,176,752,459,'① 同一预算下的三条记录  ·  示意','绿色为首次命中，灰色为空白，橙色为观察到最后仍未命中。')
    for t in range(1,7):
        add(ctext(259+90*(t-1),302,f'第 {t} 步',18,fill=MUTED))
    for j,end in enumerate([2,5,None]):
        y=334+75*j
        add(text(86,y+33,['第 2 步命中','第 5 步命中','右删失'][j],18,INK,700))
        for t in range(1,7):
            col=GREEN if end==t else MUTED if end and t>end else ORANGE if not end else BLUE
            add(node(222+90*(t-1),y,74,49,'1' if end==t else '—' if end and t>end else '0',col,19))
    add(text(86,598,'最后一行只知道 T > 6。不能给第 7 步填上命中或失败。',18,ORANGE,700))
    panel(832,176,708,459,'② AM 估计预算内的累计命中率','假设每步条件命中率分别为 0.20、0.30、0.40。')
    f=cdf(HAZARDS)
    for j,p in enumerate(f[1:]):
        y=300+68*j
        add(text(859,y+27,f'截至第 {j+1} 步',19,INK,600),hbar(1005,y,425,34,p,BLUE,f'{p:.3f}',20))
    add(note(859,517,652,['1 − 0.80 × 0.70 × 0.60 = 0.664','恰在第 3 步完成的概率为 0.224'],GREEN,87,20))
    takeaway(656,[('Maze 独立诊断  ·  表 S4','400 次尝试，6 张留出地图',['使用无 PETAL 的冻结控制器。','预算 10 步，共 274 次命中。']),('排序能力  ·  AUROC','0.547 → 0.793',['左为潜空间距离，右为 AM。','数值越大，区分成败的能力越强。']),('概率误差  ·  Brier','0.218 → 0.191',['左为验证集常数预测，右为 AM。','数值越小，概率预测越准。'])])


def segments():
    begin(4,'训练边界  ·  式 2，附录 A、C','第一段最容易，整条路线就最好吗？','教学例子有 6 步，必须分 2 段，每段 2 至 4 步。固定首尾，忽略额外分歧惩罚。点代表观测，线段代表动作。')
    panel(60,175,879,465,'① 对每个切点都算完两段','线上数字是给定的 AM 分段分数。两段的对数分数相加，等价于比较乘积。')
    for j,t in enumerate([2,3,4]):
        y=343+107*j
        col=GREEN if t==3 else BLUE
        add(text(84,y+6,f'切在 {t}',19,col,700),line(200,y,866,y,col,4))
        for k in range(7):
            add(circle(200+111*k,y,19,col if k==t else WHITE,col,2),
                ctext(200+111*k,y,str(k),17,fill=WHITE if k==t else col,weight=700))
        for a,b in [(0,t),(t,6)]:
            add(ctext(200+55.5*(a+b),y-36,f'{EDGES[a,b]:.2f}',21,fill=col,weight=700))
    panel(958,175,582,465,'② 比较完整切法','乘积用于排序，不能直接当作整项任务成功率。')
    for j,t in enumerate([2,3,4]):
        y=315+85*j
        q=EDGES[0,t]*EDGES[t,6]
        add(text(983,y+26,f'切在 {t}',18,INK,600),hbar(1080,y,585,34,q,GREEN if t==3 else BLUE,f'{q:.2f}',21))
    add(note(983,559,530,'切在 3 的乘积最大。贪心会先选 0.90。',GREEN,55,19))
    takeaway(660,[('动态规划','保留到每个端点的最佳前缀',['逐段累积，再从窗口终点回溯。','固定段数能防止通过少切几段获益。']),('边界决定两种训练数据','动作片段与真实终点',['动作片段送入宏动作编码器 M。','真实终点监督高层预测器。']),('Maze 论文配置','每个窗口 6 段，每段 10 至 32 步',['每条轨迹抽取 40 个窗口。','上方短序列仅为手算示范。'])])


def planning():
    begin(5,'在线搜索  ·  式 6，附录 E、G','离目标更近的计划，可能在第一段就走不动','教学算例。目标代价越小越好，首个路标的 AM 分数越高越好。两条候选计划使用相同的参考预算。')
    panel(60,175,740,466,'① 有墙的近路和绕行的远路','虚线是受阻方向，实线是可绕行方向。圆点为各自的首个路标。')
    add(rect(95,283,668,305,PANEL,LINE,1),rect(401,376,52,212,'#64748B','none',0,3),
        line(147,498,705,498,ORANGE,4,'8 8'),
        poly_arrow([(147,498),(276,498),(276,329),(566,329),(566,498),(681,498)],GREEN,4,r=14),
        circle(147,498,16,BLUE,WHITE,2),circle(705,498,18,WHITE,BLUE,4),
        circle(503,498,15,ORANGE,WHITE,2),circle(276,357,15,GREEN,WHITE,2),
        text(128,549,'起点',19,BLUE,700),text(684,549,'目标',19,BLUE,700),
        text(474,549,'甲',19,ORANGE,700),text(299,373,'乙',19,GREEN,700))
    panel(820,175,720,466,'② 只有首个路标接受 AM 评分','ρ 为校准并扣除分歧后的分数。这里阈值取 0.6。')
    def threshold_cost(rho):
        value = max(Decimal(0), Decimal('0.6') - Decimal(str(rho))) / 4
        return str(value.quantize(Decimal('0.001'), rounding=ROUND_HALF_UP))

    table(844,291,[87,135,83,116,128,120],[['计划','目标代价','ρ','对数项','阈值项','总成本']]+
          [[name,f'{g:.2f}',f'{r:.2f}',f'{-.2*math.log(r):.3f}',threshold_cost(r),f'{high(g,r):.3f}'] for name,(g,r) in zip('甲乙',PLANS)],62,18,2)
    add(note(844,517,670,['总成本 = 目标代价 − 0.2 ln ρ + 0.1 × max(0, 0.6 − ρ) / 0.4','低分路标多付一笔代价，仍有机会入选。'],GREEN,92,19))
    takeaway(664,[('d  ·  训练段长','候选片段实际跨几步','离线分段以该段动作数查询 AM。'),('B₀  ·  在线参考预算','给每个候选同样多的步数','用于预估首个路标的可完成程度。'),('h  ·  局部预测长度','Maze 向前看 10 步','底层在统一时距上比较效果。'),('k  ·  实际执行长度','Maze 先走 4 步','随后更新观测，两层重新规划。')])


def results():
    begin(6,'实验  ·  表 1–4、S2','多走出来的五条困难路线，和多打开的十三扇窗','左侧显示相同测试集内的仿真结果，右侧分开列出三种子仿真均值和实机计数。各行对应不同任务和预算。')
    panel(60,176,791,662,'① 固定查询集  ·  任务成功率','灰色为 HWM，蓝色为 ExAbs。右列给出两种方法的成功次数。')
    for v in range(0,101,25):
        x=243+3.92*v
        add(line(x,312,x,798,LINE,1,'4 6'),ctext(x,289,f'{v}%',16,fill=MUTED))
    for j,(task,a,b,n) in enumerate([('Maze Easy',40,40,40),('Maze Medium',37,39,40),('Maze Hard',31,36,40),
                                    ('Button–Window',0,13,60),('Reach-Wall',33,44,96),('Two-room',5,13,64),('Counterflow',71,109,200)]):
        y=330+j*69
        add(text(83,y+24,task,18,INK,650),text(663,y+24,f'{a} → {b} / {n}',18,BLUE,700))
        if a:
            add(hbar(243,y,392,14,a/n,FAINT))
        add(hbar(243,y+18,392,18,b/n,BLUE))
    panel(871,176,669,300,'② 接触操作  ·  轨迹间隔 d = 75','三种子成功率均值 ± 样本标准差（%）。')
    table(896,279,[154,260,202],[['任务','Hi-LeWM online','ExAbs'],['PushT','14.0 ± 3.5','24.0 ± 3.5'],['Cube','68.7 ± 8.3','72.7 ± 4.6']],53,19)
    panel(871,493,669,345,'③ PiPER 机械臂  ·  每格共 50 次','10 组起点与目标，各重复 5 次。下表列成功次数。')
    table(895,595,[192,136,138,152],[['实机任务','单层','HWM','ExAbs'],['越障入篮',2,10,14],['抽屉装物',0,5,8],['抬高越障',0,12,15]],50,19)


def controls():
    begin(7,'消融  ·  表 5、6、S21','换一批执行记录，为什么同一套控制器也能多成功 23 次？','左侧各行是独立配对实验，增益按原始计数计算。右侧展示另一组模块消融，不能把两边的差值累加。')
    panel(60,176,780,471,'① 每次只改变一个因素  ·  单种子配对','前三行关闭在线 AM。最后一行固定 PETAL 控制器，替换 AM 的训练标签来源。')
    table(84,285,[270,154,154,151],[['对照 → 待测','对照成功数','待测成功数','增益（百分点）'],
        ['锚点 → PETAL','207/560','258/560','+9.1'],['随机编码 → PETAL','196/560','258/560','+11.1'],
        ['全状态 → PETAL','205/500','247/500','+8.4'],['锚点标签 → 匹配标签','181/410','204/410','+5.6']],55,18,4)
    add(note(84,576,731,'23 / 410 ≈ 5.61%。这一组只替换在线评分使用的 AM。',BLUE,50,18))
    panel(860,176,680,471,'② 高层重训后，加上哪些在线模块？','L2 使用 AM 选出的训练分段。以下各列均从 L2 出发。')
    table(883,285,[190,116,145,179],[['成功率（%）','L2','+PETAL','+PETAL 与 AM'],
        ['Maze Hard','82.5','85.0','90.0'],['Two-room','9.4','15.6','20.3'],['Reach-Wall','36.5','47.9','45.8'],['Counterflow','37.5','56.5','54.5']],55,18)
    add(note(883,576,632,'后两行单加 PETAL 的均值更高。',ORANGE,50,18))
    takeaway(668,[('表 5  ·  共 11 个设置','9 个设置仅靠重训就有提高','比较 L2 与 HWM，高层训练片段发生变化。'),('表 S21  ·  固定高层和执行器','4 个设置的成功数都增加','要检验标签匹配，先固定实际执行动作的策略。'),('表 4  ·  实机限制','最高 15 / 50','单视角下，夹爪闭合和抓住把手仍容易出错。')])


def wechat_cover():
    dest=Path(__file__).resolve().parents[2]/'wechat'/'src'
    dest.mkdir(exist_ok=True,parents=True)
    navy='#1f4e9e'
    P.clear()
    window(686,321,True,navy)
    add(circle(571,407,42,WHITE,ORANGE,9),circle(571,407,22,ORANGE,ORANGE),
        arrow(629,407,670,407,navy,5),ctext(768,625,'ExAbs-JEPA',97,fill=navy,weight=800))
    art=[document(''.join(P),1536,1024)]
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
    for i,draw in enumerate([cover,loop,petal,am,segments,planning,results,controls]):
        P.clear()
        draw()
        add(footer(i))
        render(NAMES[i],''.join(P))
    if '--wechat' in sys.argv:
        wechat_cover()
    if '--preview' in sys.argv and '--svg-only' not in sys.argv:
        preview()
