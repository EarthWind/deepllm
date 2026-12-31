"""JEPA-SIM · run with Python 3. Use --svg-only for vector sources, --wechat for covers, --preview for an index."""
from pathlib import Path
import subprocess
import sys

from lib import (
    BLUE, BLUE_LL, GREEN, GREEN_LL, INK, LINE, MUTED, ORANGE, ORANGE_LL,
    PANEL, PANEL2, arrow, box, ctext, document, footer, header, line, mix,
    circle, path, poly_arrow, raster, rect, render, text,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'code'))
import jepa_sim_minimal as demo

NAMES = ["00-cover","01-loop","02-interface","03-projection","04-rollout","05-planning","06-execution","07-ablation"]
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


def chain(x, y, labels, widths, colors, gap=58, h=74):
    for j, (label, w, color) in enumerate(zip(labels, widths, colors)):
        if j:
            add(arrow(x-gap+8, y+h/2, x-8, y+h/2, MUTED, 2.6))
        add(node(x, y, w, h, label, color, 20))
        x += w+gap


def metric(x, y, w, label, value, color, size=22):
    add(text(x,y,label,17,MUTED,600),text(x+w,y,value,size,color,750,anchor='end'))


def road(x,y,w,h,layout=False,shift=0):
    """Perspective sketch, not a benchmark image."""
    add(rect(x,y,w,h,PANEL,LINE,1,8))
    mid=x+w/2
    add(path(f'M{mid-w*.10} {y+12} h{w*.20} L{x+w-15} {y+h-10} H{x+15} Z','none',0,'#e2e8f0'))
    for f in (-1,1):
        add(line(mid+f*w*.09,y+14,mid+f*w*.41,y+h-13,GREEN if layout else WHITE,3))
    add(line(mid,y+15,mid,y+h-13,WHITE,3,'10 8'))
    for a,b,r in [(.43,.29,.085),(.64,.58,.155)]:
        xx,yy=x+w*a,y+h*b+shift
        ww=w*r
        add(rect(xx-ww/2,yy,ww,ww*.62,ORANGE if layout else BLUE,'none',0,3))
        if not layout:
            add(rect(xx-ww*.35,yy+3,ww*.70,ww*.19,BLUE_LL,'none',0,1),
                line(xx-ww*.38,yy+ww*.48,xx+ww*.38,yy+ww*.48,WHITE,2))


def fmap(x,y,cell,cols=10,rows=6):
    for i in range(cols):
        for j in range(rows):
            c=GREEN if abs(i-cols/2)<.4+j*.48 else BLUE
            weight=.16+.68*((i*13+j*17+i*j*3)%19)/18
            add(rect(x+i*cell,y+j*cell,cell-1,cell-1,mix(WHITE,c,weight),'none',0,1))


def cover():
    add(text(60,80,'论文方法图解  ·  共 8 张',18,MUTED,700),text(60,161,'JEPA-SIM',63,INK,800),
        text(60,222,'Render-Free Closed-Loop Driving Simulation',26,INK,700),
        text(60,283,'不用画出下一帧，驾驶模型还能接着开吗？',25,INK,700),
        text(60,325,'Linqi Yang、Shengyi Chen、Mantang Guo、Xiaozhi Chen   ·   2026.12',17,MUTED),
        rect(60,358,695,173,PANEL,LINE,1.3,12),text(84,398,'一句话',18,BLUE,700),
        text(84,439,['先用真实图像启动，再根据已经执行的自车运动、','目标时刻的布局和特征历史，直接预测驾驶模型','下一步要读的特征。原有规划模块继续工作。'],21,INK,500,lh=1.58),
        text(60,579,'目录',18,MUTED,700))
    for j,s in enumerate(['动作如何改变观测','三套系统的特征接口','投影与特征搬移','让预测进入历史','公开数据集的开环结果','内部闭环七项指标','消融与特征漂移']):
        add(text(60+345*(j%2),617+34*(j//2),f'{j+1:02d}   {s}',18,INK,500))
    panel(780,60,760,676,'同一套 UniAD，换一种观测来源','nuScenes  ·  表 1  ·  每步生成观测的时间，示意图非实拍。')
    road(822,178,241,147)
    fmap(1272,182,23)
    add(arrow(1085,250,1245,250,BLUE,2.3),ctext(1166,223,'图像编码',17,fill=BLUE,weight=700),
        ctext(942,356,'渲染相机图像',18,weight=600),ctext(1387,356,'相机特征',18,weight=600),
        node(820,394,299,60,'历史 + 动作 + 布局',GREEN,18),
        poly_arrow([(1127,424),(1386,424),(1386,379)],GREEN,2.6),
        ctext(1244,398,'直接预测',17,fill=GREEN,weight=700))
    for i,(label,k,col) in enumerate([('SplatAD',280,BLUE),('JEPA-SIM',28,GREEN)]):
        y=516+58*i
        add(ctext(816,y,label,18,anchor='start',weight=700),rect(964,y-12,k*1.5,24,col,'none',0,4),
            ctext(979+k*1.5,y,f'{k} ms',18,anchor='start',fill=col,weight=700))
    add(note(814,633,690,'只计渲染与编码或特征预测，不含下游规划和控制。',ORANGE,58,18))
    for j,(s,t) in enumerate([('10×','nuScenes  ·  观测生成相对 SplatAD'),('0.454 m','nuScenes  ·  4 秒偏移的 Plan ADE'),('60 个场景','内部闭环  ·  对照同模型实车执行'),('6 / 7','内部闭环  ·  七项误差中六项最低')]):
        x=60+374*j
        add(rect(x,759,358,88,PANEL,LINE,1,10),text(x+16,797,s,26,BLUE,700),text(x+16,829,t,16,MUTED))


def loop():
    begin(1,'观测与动作  ·  图 2，式 1–3','车偏离原来的路线后，谁来生成下一次观测？','闭环示意。蓝色是保留的驾驶系统，绿色是预测路径，橙色代表执行后的条件。冻结权重的模块仍会更新状态。')
    panel(60,178,1480,460,'① 用真实帧初始化，然后让动作决定下一步视角','以融合前的相机特征为例。闭环来自内部系统，公开 UniAD 评测沿日志位姿更新。')
    chain(98,305,['相机特征','融合与记忆','规划轨迹','控制器执行','更新自车位姿'],[186,211,186,206,239],[BLUE,BLUE,BLUE,ORANGE,ORANGE],gap=83,h=65)
    add(node(1184,496,273,62,'相对运动 + 新布局',ORANGE,19),
        poly_arrow([(1339,377),(1339,488)],ORANGE,2.4),
        node(834,496,227,62,'特征预测器',GREEN,20),arrow(1176,527,1069,527,GREEN,2.4),
        node(483,496,225,62,'下一帧特征',GREEN,20),arrow(825,527,717,527,GREEN,2.4),
        poly_arrow([(475,527),(191,527),(191,378)],GREEN,2.4),
        ctext(312,502,'恢复宿主数值尺度',17,fill=GREEN,weight=600),
        poly_arrow([(595,488),(595,439),(948,439),(948,488)],GREEN,2.2),
        ctext(771,419,'回填标准化历史',17,fill=GREEN,weight=600),
        poly_arrow([(398,378),(398,430),(490,430),(490,378)],BLUE,2),
        ctext(444,459,'宿主记忆',16,fill=BLUE,weight=700))
    takeaway(659,[('输入','已经执行的运动','控制器实际走过的相对位姿决定新视角。'),('状态','两份历史分别滚动','预测器保存窗口，驾驶模型更新自身记忆。'),('边界','周围车辆按日志行驶','没有额外行为模型时，它们不会主动让行。')])


def interfaces():
    begin(2,'预测位置  ·  附录 A，图 S1–S2、表 S3','相机特征还是融合后的鸟瞰图？先找到模型的接入口','三套预测器分别训练。箭头表示数据传递，绿色框是生成步骤中直接预测的量。图中省略批维。')
    panel(60,178,819,462,'① 相同的预测思路，三个输出位置','前两行保留原模型的融合，第三行从任务头前的 BEV 接入。')
    for i,(lab,a,b) in enumerate([('内部系统  ·  7 路相机','384 通道相机特征','场景编码、记忆、规划'),('nuScenes  ·  UniAD','6 路 × 4 层 FPN','BEVFormer、记忆、规划'),('OpenScene  ·  Latent TransFuser','512 × 8 × 8 BEV','单帧任务头')]):
        y=292+112*i
        add(text(90,y,lab,17,MUTED,700))
        chain(90,y+14,[a,b],[299,350],[GREEN,BLUE],gap=78,h=53)
    panel(898,178,642,462,'② 放大 UniAD 的每路相机','各层先补边再切块，输出端裁回原尺寸。')
    rows=[['层','原始网格','补边后','块边长','词元数']]
    for i,((h,w),(ph,pw),p,n) in enumerate(demo.pyramid()):
        rows.append([f'P{i+3}',f'{h} × {w}',f'{ph} × {pw}',p,n])
    table(925,281,[70,143,138,104,130],rows,46,17,1)
    add(note(927,543,584,'6 路 × 4 层 × 15 × 25 = 9000 个视觉词元 / 帧',GREEN,59,18))
    takeaway(659,[('内部系统','4626 个视觉词元 + 2 个条件词元','每个相机按原尺寸预测，另加运动与状态。'),('nuScenes','四帧上下文共 36,000 个词元','同一帧里，所有词元共享运动调制参数。'),('OpenScene','每帧只需 64 个 BEV 词元','预测器保留历史，单帧规划器没有流式记忆。')])


def projection():
    begin(3,'动作与布局  ·  §3.2，附录 A.3.1','同一辆前车，换了观察位置，特征应该落在哪一格？','左边给出简化针孔相机示例，坐标单位为像素。右边单独演示特征反向采样。两种位移没有直接的数值等价关系。')
    panel(60,178,761,462,'① 用执行后的位姿投影目标布局','相机向前 5 m、向右 0.5 m。假设目标静止，色块为位置示意，非等比。')
    for j,uv in enumerate([demo.project(2,20),demo.project(2,20,.5,5)]):
        x=89+364*j
        road(x,296,335,162,True,j*10)
        add(ctext(x+167,492,('原位置' if j==0 else '新位置')+f'   ({uv[0]:.0f}, {uv[1]:.0f})',18,weight=600))
    add(note(89,536,700,'地面点向下移动 10 px。填充框保留内部覆盖，折线标出车道与路缘。',GREEN,63,16))
    panel(840,178,700,462,'② P3 / P4 先反向采样，再加残差','一维切片。中间格向右查找 0.25 格，取相邻两格的加权和。')
    for i,v in enumerate([2,6,10]):
        add(node(913+191*i,305,129,61,str(v),BLUE,22))
    add(arrow(1168,374,1209,418,GREEN,2.6),arrow(1359,374,1231,418,GREEN,2.6),
        ctext(1111,407,'75%',17,fill=GREEN),ctext(1360,407,'25%',17,fill=GREEN),
        node(1101,428,242,57,'采样值 7',GREEN,20),
        note(872,536,634,'预测残差为 −1 时，输出为 6。P5 / P6 直接在上一帧上加残差。',BLUE,63,16))
    takeaway(659,[('动作','相对平移与航向变化','nuScenes 用 AdaLN 调制同帧的所有词元。'),('布局','相机视野中的位置','来自目标时刻的车辆框和地图几何投影。'),('预测','恢复原生特征网格','这里没有生成供驾驶模型再次编码的照片。')])


def training():
    begin(4,'递推训练  ·  图 3，式 4–7、表 S4','第五次调用预测器时，窗口里已经没有真实帧','nuScenes 的 K = 4 示例。R 表示真实特征，P 表示预测特征。所有监督目标都由冻结编码器从真实图像提取。')
    panel(60,178,846,462,'① 滑动窗口  ·  只画前五次调用','第一次因果前向同时监督四个前缀，图中只画它的最后一个输出。')
    for j,(h,target) in enumerate(demo.windows(4,5)):
        y=289+j*63
        add(ctext(108,y+22,str(j+1),17,fill=MUTED,weight=600))
        for k,name in enumerate(h):
            add(node(151+k*92,y,78,43,name,GREEN if name[0]=='R' else BLUE,18))
        add(arrow(521,y+22,570,y+22,MUTED,2),node(581,y,89,43,'P'+str(target),BLUE,18),
            ctext(723,y+22,'对照',16,fill=MUTED),node(772,y,91,43,'R'+str(target),GREEN,18))
    panel(925,178,615,462,'② 从真实历史切到预测历史','两组微调从相同的 12,000 步 TF 初始化出发。')
    table(952,288,[257,140,162],[['阶段','更新数','预测步 F'],['TF 对照','6000','1'],['递推微调','6000','2 → 4 → 8']],53,18,2)
    add(text(956,489,'第 1000 步升到 4，第 2000 步升到 8。',18,INK,600),
        note(953,530,556,'每次丢掉最老一帧，新预测断开梯度后再喂回。',BLUE,63,17))
    takeaway(659,[('第一步','复用 TF 的最后一个预测','这一步的误差已经计入 TF，不重复相加。'),('训练目标','每层先平均，四层等权','再把 TF 均值和剩余 F − 1 项相加除以 F。'),('评估','递推不等于闭环','动作沿日志时，即使回填预测也仍是开环。')])


def planning():
    begin(5,'开环结果  ·  表 1–2','用同一套规划器，换掉观测后，计划偏了多远？','Plan ADE 与 FDE 比较同一模型在生成观测和真实图像下的计划。横轴为从真实锚点开始连续生成观测的时长。')
    panel(60,178,813,462,'① nuScenes  ·  Plan ADE（m，越低越好）','每个偏移 3878 个匹配目标，来自 150 个验证场景。线段仅连接报告点。')
    for i in range(5):
        y=565-62*i
        add(line(145,y,807,y,LINE,1),ctext(132,y,f'{i*.2:.1f}',15,anchor='end',fill=MUTED))
    for dt in demo.OFFSETS:
        add(ctext(145+(dt-.5)*175,587,f'{dt:.1f} s',16,fill=MUTED))
    for j,(name,col) in enumerate([('SplatAD',ORANGE),('OmniRe',BLUE),('JEPA-SIM',GREEN)]):
        x=162+j*209
        add(line(x,285,x+28,285,col,3),ctext(x+38,285,name,16,anchor='start',weight=700,fill=col))
        coords=[(145+(dt-.5)*175,565-v*310) for dt,v in zip(demo.OFFSETS,demo.ADE[name])]
        add(path('M'+' L'.join(f'{x},{y}' for x,y in coords),col,3))
        for xx,yy in coords:
            add(circle(xx,yy,4,col,col))
        add(ctext(772,coords[-1][1]-9,f'{demo.ADE[name][-1]:.3f}',17,anchor='start',fill=col,weight=700))
    panel(892,178,648,462,'② OpenScene  ·  NAVSIM 评估','Latent TransFuser 的最终融合 BEV，131 份日志，11,774 个目标。')
    table(919,287,[174,137,137,142],[['JEPA-SIM','0.5 s','1.0 s','1.5 s'],['ADE（m）','0.293','0.364','0.421'],['FDE（m）','0.743','0.924','1.073']],52,18,1)
    add(text(922,491,'0.5 秒的观测耗时，按表中取整值换算',18,INK,600),
        note(921,527,589,'JEPA-SIM 14 ms   ·   SplatAD 112 ms   ·   OmniRe 248 ms',GREEN,65,17))
    takeaway(659,[('nuScenes  ·  4.0 s','相对 OmniRe，ADE 低 29.2%','比较同一偏移处的 0.454 m 与 0.641 m。'),('OpenScene  ·  0.5 s','相对渲染方法约快 8–26 倍','只比较观测生成，规划与控制未计时。'),('跨论文比较','FlowSim 的目标集合不同','已发表均值可对照，不能当作逐帧配对。')])


def execution():
    begin(6,'闭环结果  ·  表 3，图 5','换成实车执行轨迹作参照，七项误差中六项最低','内部 60 个场景。与同一冻结驾驶模型实车执行记录相比，所有误差越低越好。周围车辆按日志轨迹运动。')
    panel(60,178,864,462,'① 执行一致性  ·  每行最低值用绿色标出','修复版在渲染后加入扩散修复。短横线表示原表未提供该项。')
    rows=[['指标','3DGS 内部版','加修复','JEPA-SIM'],['轨迹 ADE（m）','0.964','0.914','0.848'],['轨迹 FDE（m）','2.945','2.734','2.545'],['末速误差（m/s）','1.255','1.258','1.037'],['横向误差（m）','0.292','0.230','0.244'],['纵向误差（m）','—','0.826','0.721'],['最终航向误差（°）','3.88','3.57','3.51'],['平均航向误差（°）','2.01','1.81','1.77']]
    for j,row in enumerate(rows):
        y=278+42*j
        add(rect(88,y,806,42,PANEL2 if not j else WHITE,'none',0,2),line(88,y,894,y,LINE,1))
        for i,(x,s) in enumerate(zip([101,444,623,807],row)):
            best=j and i==(2 if j==4 else 3)
            add(ctext(x,y+21,s,17,anchor='middle' if i else 'start',fill=GREEN if best else INK,weight=800 if best or not j else 500))
    panel(944,178,596,462,'② 每步观测耗时  ·  毫秒','用表 3 的总耗时展示，含修复与编码（如有）。')
    for j,(label,value,c) in enumerate([('3DGS 内部版',361,BLUE),('加扩散修复',4563,ORANGE),('JEPA-SIM',45,GREEN)]):
        y=312+j*85
        metric(977,y,523,label,f'{value} ms',c)
        add(rect(977,y+15,515,16,PANEL2,'none',0,2),rect(977,y+15,515*value/4563,16,c,'none',0,2))
    add(note(976,547,529,'按未舍入耗时，作者报告约 8.1× 和 102.3×。',BLUE,56,17))
    takeaway(659,[('与基础 3DGS 比','轨迹 ADE 降低 12.0%','末点误差 FDE 从 2.945 m 降至 2.545 m。'),('横向误差例外','修复版低 0.014 m','0.230 m 对 0.244 m，修复耗时也更长。'),('适用范围','只衡量与同模型实车的一致性','不能从这些误差推出安全性或交互真实性。')])


def ablation():
    begin(7,'组件消融与特征漂移  ·  表 4–5','单步几乎打平，连续生成八步以后呢？','左边比较 nuScenes 的计划偏差。右边直接检查融合前特征，使用单独匹配的 30 个场景和每个偏移 761 个目标。')
    panel(60,178,813,462,'① 哪个部件影响计划  ·  Plan ADE（m）','每列是不同的观测偏移。TF-only 仅使用真实历史训练，评估仍递推。')
    rows=[['配置','0.5 s','1.5 s','2.5 s','4.0 s']]
    for label,row in [('完整模型',demo.ADE['JEPA-SIM']),('仅 TF',demo.ADE['TF-only']),('无布局',demo.ADE['No layout']),('无视觉特征',(.374,.483,.512,.526)),('单帧上下文',(.174,.294,.369,.464)),('无地图',(.174,.289,.373,.459)),('直接预测 BEV',demo.ADE['Direct BEV'])]:
        rows.append([label,*[f'{v:.3f}' for v in row]])
    table(88,282,[216,135,135,135,135],rows,41,17,1)
    panel(892,178,648,462,'② 特征离真值有多远  ·  原始尺度','JEPA-SIM 的特征 L1 越低越好，余弦相似度越高越好。')
    table(922,279,[184,192,209],[['偏移','L1 ↓','余弦 ↑'],['0.5 s','2.038','0.789'],['1.5 s','2.273','0.735'],['2.5 s','2.374','0.710'],['4.0 s','2.461','0.687']],43,18,4)
    add(note(924,531,582,'SplatAD 在同一组目标上固定为 2.970 和 0.563。',BLUE,62,17))
    takeaway(659,[('0.5 秒偏移','仅 TF 的 ADE 低 0.001 m','四舍五入后的 FDE 同为 0.340 m。'),('4 秒偏移','递推微调比仅 TF 低 14.3%','同一 UniAD 接口下，ADE 从 0.530 到 0.454。'),('不要跨系统套用','直接预测 BEV 在这里更差','OpenScene 有不同的宿主和训练配置。')])
def wechat_cover():
    dest=Path(__file__).resolve().parents[2]/'wechat'/'src'
    dest.mkdir(exist_ok=True,parents=True)
    navy='#1f4e9e'
    P.clear()
    add(path('M591 507 L720 307 H816 L945 507 Z',navy,1,navy),
        line(768,325,768,492,WHITE,8,'19 16'))
    for i in range(3):
        for j in range(3):
            add(rect(804+26*i+12*j,412+j*25,21,20,ORANGE if i==j else '#bfdbfe','none',0,3))
    add(ctext(768,578,'JEPA-SIM',73,fill=navy,weight=800))
    art = document(''.join(P),1536,1024)
    svg=dest/'cover.svg'
    svg.write_text(art,encoding='utf-8')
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
    for i,draw in enumerate([cover,loop,interfaces,projection,training,planning,execution,ablation]):
        P.clear()
        draw()
        add(footer(i))
        render(NAMES[i],''.join(P))
    if '--wechat' in sys.argv:
        wechat_cover()
    if '--preview' in sys.argv and '--svg-only' not in sys.argv:
        preview()
