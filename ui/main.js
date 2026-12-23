function startCL(D, online) {
  const host=document.getElementById("cl-host");
  if(host.shadowRoot) return;
  const root=host.attachShadow({mode:"open"});
  const $=id=>root.getElementById(id);
  const esc=x=>String(x??"").replace(/[&<>"']/g,k=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[k]));
  const pick=n=>D.cases.find(q=>q.row===Number(n));
  const sw={55:'Jeff Koinange 在哪所大学读书？',12:'科菲·安南有几个孩子？',41:'Njombe 地区有多少居民？',2:'塞内加尔在哪一年独立？',28:'Joachim Kimario 在哪一年开始音乐生涯？'};
  const gloss={55:'Jeff Koinange 就读于纽约大学。',12:'“人，人。”',41:'Njombe 地区有 702,097 名居民。',2:'我没有足够的证据。',28:'Joachim Kimario 于 2003 年开始音乐生涯。'};
  const fact={wrong:"错误",correct:"正确",uncertain:"无法核实",supported:"证据支持",insufficient:"证据不足",contradiction:"证据矛盾"};
  const acts={accept:"直接接受",rewrite:"重答后作答",rewrite_abstention:"最终拒答",low_support:"支持分不足，拒答",initial_abstention:"拒答",single:"单次作答"};
  const names={A:"闭卷",B:"单语 RAG","B+":"单语重答",C:"轻量 CL-RAG"};
  const tabs=["智能问答","方案对比","校验分析","实验结果"];
  const num=x=>String(x).padStart(2,"0");
  const rankNumber=x=>x==null?fmt(null):x.toFixed(3);
  const fmt=x=>x==null?"未记录":x<0?"拒答标记 (−1)":x.toFixed(3);
  const pct=x=>(x*100).toFixed(2)+"%";
  const button=(s,a,style="outline",more="")=>`<button type="button" class="${style}" data-act="${a}" ${more}>${s}</button>`;
  const tag=(s,kind="")=>`<span class="tag ${kind}">${s}</span>`;
  const kv=(k,v)=>`<div class="kv"><span>${k}</span><strong>${v}</strong></div>`;
  const note=s=>`<p class="note">${s}</p>`;
  const fold=(k,v,open=false)=>`<details ${open?"open":""}><summary>${k}</summary><div class="detail">${v}</div></details>`;
  const table=(heads,rows)=>`<div class="scroll"><table><thead><tr>${heads.map(h=>'<th>'+h+'</th>').join('')}</tr></thead><tbody>${rows.map(row=>'<tr>'+row.map(a=>'<td>'+a+'</td>').join('')+'</tr>').join('')}</tbody></table></div>`;
  const title=(s,b="")=>`<h1>${s}</h1>${b?note(b):""}`;
  let tab=0, q=null, mode=false, th=0, search="",showA=false,showPlus=true,section=0,extra="",busy="",err="",controller,version=0;
  const emptyDraft=(lang='sw')=>({lang,text:'',translated:'',approved:''});
  let draft=emptyDraft(),saveOpen=[];
  const controls=(g)=>button("运行 "+g,"run:"+g,"outline",busy?"disabled":"");
  const head=()=>`<header><div class="wrap flex"><div class="brand"><svg width="34" height="34" viewBox="0 0 36 36" aria-hidden="true"><path fill="#79c0ff" d="M2 6l14 5v21L2 27z"/><path fill="#fff" d="M34 6l-14 5v21l14-5z"/><path fill="#9fdcd9" d="M6 2l12 4 12-4-12 7z"/></svg> CL-RAG Lite</div><span class="brandText">斯瓦希里语事实问答</span><small>${esc(D.version)} · lite-v5　 /　 multilingual-E5-base　 +　 Qwen3-8B</small></div></header>
    <nav><div class="wrap flex"><div class="tabs">${tabs.map((n,i)=>button(n,'tab:'+i,tab===i?"active":"bare",tab===i?'aria-current="page"':'')).join('')}</div>
    <div class="mode"><span><i class="${mode&&tab!==3&&online?"live":""}"></i>${mode&&tab!==3?(online?'实时问答　/　应用库 · 978 个来源':'离线预览　/　不会发送请求'):'历史回放　/　实验库 · 357 个来源'}</span>${button(mode&&tab!==3?'返回历史回放':online?'切换到实时问答':'预览实时表单',mode&&tab!==3?'history':'live','outline small')}</div></div></nav>`;
  function matches(){
    const s=search.trim().toLowerCase();
    const all=s?D.cases.filter(r=>/^\d{1,2}$/.test(s)?r.row===Number(s):r.question_sw.toLowerCase().includes(s)||r.qid.includes(s)||(sw[r.row]||'').toLowerCase().includes(s)):[55,12,41,2,28].map(pick);
    return `<div class="flex spread"><h2>${s?'匹配结果 · '+all.length:'典型问题'}</h2><small>${s?'按题号选择':'C 组 · 轻量 CL-RAG'}</small></div>
      ${all.map(r=>`<button class="case" data-act="case:${r.row}"><b>${num(r.row)}</b><span>${esc(sw[r.row]||r.question_sw)}</span><small>${esc(sw[r.row]?r.question_sw:r.qid)}</small><em>查看案例　›</em></button>`).join("")||note("没有匹配的归档题。可清空搜索，或切换到实时问答。")}`;
  }
  function home(){
    return title("想了解哪个问题？",online?"在 60 道历史题中查找，或切换到实时问答自由提问。":"浏览 60 道历史题，或预览实时提问表单。离线模式不调用模型。")+
    `<div class="panel search"><div class="field"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="10" cy="10" r="7"/><path d="m15 15 6 6"/></svg><input id="search" aria-label="搜索归档" placeholder="输入斯语关键词、示例中文、行号或题号，例如 Jeff Koinange" value="${esc(search)}">${button("清空","clear","link")}</div></div>
    <div class="panel" id="list">${matches()}</div>`+fold("浏览全部 60 道题",D.cases.map(r=>button(num(r.row)+"　"+esc(r.question_sw),'case:'+r.row,'textrow')).join(''));
  }
  function question(){
    return `<div class="question"><div><b>${mode?'本次请求':'第 '+num(q.row)+' 题'}</b><div><h1>${esc(q.question_sw)}</h1>${mode?note('应用试用 · 未人工复核')+(q.lang==='zh'?note('中文原问　'+esc(q.text)+(q.edited?'　·　译文已手动修改':'')):q.source==='example'?note('双语示例 · '+esc(D.examples[q.example_id].zh)):q.source==='example_edited'?note('已修改示例 · 使用当前斯语问题'):note('斯语直接输入')):note(sw[q.row]?esc(sw[q.row])+"　·　示例释义":q.qid)}</div></div>${button(mode?"重新提问":"返回选题","back")}</div>`;
  }
  function evidence(g,r){
    if(g==="A")return note("闭卷作答，检索与证据校验不适用。");
    const ranks=q.rankings||{};
    return `<h3>实际输入的证据 <small>共 ${r.docs.length} 段</small></h3>`+r.docs.map((d,i)=>{
      const pos=k=>(ranks[k]||[]).indexOf(d.id)+1;
      const before=d.before||pos(g==="C"?"before":"baseline"), after=d.after||pos("after");
      return fold(`<b>${num(i+1)}</b>　${esc(d.title||d.parent)}　<small>${d.lang==="sw"?"斯语原文":"英语译文"}</small>`,
        `<p lang="${d.lang}">${esc(d.text)}</p><small>${esc(d.id)} · 初检 #${before||'—'}${g==='C'?' · 重排 #'+(after||'—'):''}</small>`+
        note(mode?`初检分 ${rankNumber(d.retrieval_score)}${g==="C"?" · 重排分 "+rankNumber(d.rerank_score)+" · 初答支持分 "+(d.segment_support==null?"拒答，未评分":fmt(d.segment_support))+(r.rewrite?" · 重答支持分 "+(d.rewrite_support==null?"拒答，未评分":fmt(d.rewrite_support)):""):""}`:(g==='C'?'逐段支持分与候选分数':'候选分数')+'原实验未记录。'));
    }).join("")+(mode&&r.ranking?.length?fold('前十候选与来源编号',table(['初检','重排','证据块编号'],r.ranking.map(x=>[x.before,g==='C'?x.after:'—',esc(x.id)]))):'');
  }
  function review(g,r){
    if(mode)return tag('未人工复核');
    const info={55:'B 与 C 都读到了提及纽约大学的同一段原文。C 的初答即被接受，未发生重答。',12:'回答没有给出孩子数量。第一段证据的最后一句说明他有三个孩子。',41:'重答得到的数字与数据集一致，不能当作当前人口数据。',2:'第一段提到 1960 年，但讲的是加蓬。两次都未给出塞内加尔独立的年份。',28:'这一回答与标注年份不一致。即使将阈值设为 0.800，也不会触发重答。'};
    const conflict={31:'相同回答与材料，两批证据标签不同。',56:'同答异判，出生地有争议。',58:'同答异判，题目问国家，回答只给地区。'};
    const warning=conflict[q.row]&&['B+','C'].includes(g)?note('复核提示　'+conflict[q.row]+' 原判保留。'):'';
    return warning+fold('参考答案与人工复核',kv('事实判断',r.abstained?'拒答 · 不计错':fact[r.fact]||'未复核')+kv('证据标签',fact[r.evidence_label]||'不适用')+note('标注参考　'+esc(q.references.map(x=>x.answer_sw).join(' / ')))+(g==='C'&&info[q.row]?note(info[q.row]):'')+(r.review_id?note('复核编号　'+esc(r.review_id)):''));
  }
  function answer(g,r){
    const tr=r.translation;
    const fixed=/^(?:jibu[\s:：,，—-]+)?sina ushahidi wa kutosha[.!?。！？]*$/i.test(r.answer.trim());
    let zh=mode?r.chinese:fixed?'我没有足够的证据。':(g==="C"?gloss[q.row]:g==='B+'&&q.row===12?'科菲·安南有三个孩子。':['B','B+'].includes(g)&&q.row===55?"Jeff Koinange 就读于内罗毕大学。":"");
    return `<div class="flex spread"><h2>${g}　${names[g]}</h2>${tag(r.abstained?'拒答':acts[r.action],r.abstained?'warn':'')}</div><p class="answer" lang="sw">${esc(r.answer)}</p>`+
      (zh?note(((tr?.method==='fixed'||(!mode&&fixed))?'固定释义':mode?'模型翻译':'示例释义')+'　'+esc(zh)):'')+(mode&&tr?.method==='failed'?'<div role="alert" class="box caution">未显示译文。'+esc(tr.issues.join('、'))+'。请参考斯语原文。</div>':'')+
      (mode&&!tr?button('翻译回答为中文','zh:'+g,'link',busy?'disabled':''):'');
  }
  function stats(g,r){
    return kv('初答支持分',g==='C'?fmt(r.initial_support):"不适用")+
      (g==='C'?kv('正式阈值','0.000')+kv('重答',r.calls===2?'已触发':'未触发')+(r.calls===2?kv('重答支持分',fmt(r.rewrite_support)):''):'')+
      kv('逻辑生成次数',r.calls+' 次')+kv('生成耗时',r.generation_ms==null?'跨批次，未合计':r.generation_ms.toFixed(2)+' ms')+
      (g==='B+'?note((mode?'实时独立生成初答。':r.reused_b?'复用 B 的原答和复核。':'复用 B 的初答与证据。')+(r.calls===2?'初答拒答，追加一次重答。':'初答已作答，未重答。')):'')+
      (mode?fold("实时调用详情",kv("回答缓存","关闭")+kv("实际问答推理",r.calls+" 次")+kv('输入翻译（共享）',q.translations+' 次')+kv('回答翻译',(r.translation?.translation_calls||0)+' 次')+kv('请求编号',esc(q.id))+kv("检索与截断",r.retrieval_ms+' ms')+kv("校验",r.verify_ms+' ms')+kv("本组端到端",r.total_ms+" ms")+note("端到端含本组模型准备，不含独立的翻译和网络耗时。")):"")+
      (['B+','C'].includes(g)?fold("初答与重答过程",'<b>初答</b><p>'+esc(r.initial)+'</p>'+(r.calls===2?'<b>重答</b><p>'+esc(r.rewrite)+'</p>':note(g==="C"?"初答达标，直接接受。":"未触发重答。"))):'');
  }
  function detail(){
    const r=q.groups.C;
    return question()+`<div class="cols"><div class="panel top">${answer("C",r)}</div>
      <aside class="panel"><h2>处理记录</h2>${stats("C",r)}${review("C",r)}
      <div class="stack">${button("查看方案对比","tab:1","primary")}${button("查看校验过程","tab:2")}</div></aside>
      <div class="panel bottom">${evidence("C",r)}</div></div>`;
  }
  function compare(){
    return question()+`<div class="flex spread tools"><span>${mode?"同一斯语问题 · 各组独立推理":"同一历史题 · B+ 沿用 B 的初答与证据"}</span><div class="chips">${button(showPlus?"移除 B+ 重答":"加入 B+ 重答","plus")}${button(showA?"移除 A 闭卷":"加入 A 闭卷","toggle")}</div></div><div class="compare ${showA&&showPlus?"quad":showA||showPlus?"triple":""}">`+
      [...(showA?['A']:[]),'B',...(showPlus?['B+']:[]),'C'].map(g=>{
        const r=q.groups[g];
        return '<div class="panel">'+(r?answer(g,r)+stats(g,r)+review(g,r)+evidence(g,r):'<h2>'+g+'　'+names[g]+'</h2>'+note('尚未执行。使用同一份斯语问题。')+controls(g))+'</div>';
      }).join('')+'</div><div class="tools">'+button("检查 C 的决策","tab:2","primary")+'</div>';
  }
  function simulate(){
    const r=q.groups.C,low=r.initial_support<th;
    const label=!mode&&r.calls===1?' · 原初答复核'+fact[r.fact]:'';
    let right='';
    if(!mode){
      const all=D.cases.map(x=>x.groups.C), hit=all.filter(x=>x.initial_support<th);
      right=`<h2>全体测试题会怎样？</h2>${kv('预计触发重答','<b>'+hit.length+' / 60 题</b>')}<div class="bar"><div style="width:${hit.length/60*100}%"></div></div>`+
        [['初始拒答',a=>a.initial_support<0],...['wrong','correct','uncertain'].map(k=>[fact[k]+'初答',a=>a.initial_support>=0&&a.fact===k])].map(([s,f])=>kv(s,hit.filter(f).length+" / "+all.filter(f).length)).join('')+
        note("分子是该类中需重答的题数。触发重答不能说明能纠正几道错题。")+
        button("保持 "+fmt(th)+"，查看第 "+(q.row===55?'12':'55')+" 题","keep:"+(q.row===55?'12':'55'),"primary wide");
    } else {
      right='<h2>仅本次请求</h2>'+note("试用数据不计入测试统计。临时重答单独记录，正式回答不变。")+
        (low?button(r.calls===2||q.trial?"查看已有重答的判定":"执行一次临时重答","retry","primary",busy?'disabled':''):note("当前初答达标，无需重答。"))+
        (low&&q.trial&&q.trial.threshold===th?'<h3>临时结果</h3>'+note(q.trial.reused?'复用本次已有重答':'本次新生成')+'<p>'+esc(q.trial.answer)+'</p>'+kv("重答支持分",fmt(q.trial.score)):'');
    }
    $('decision').innerHTML=`<strong>${low?'将触发重答':'接受初答'}${label}</strong>${note('仅模拟首次决策。支持分衡量证据支持程度，不能当作答对概率。')}`;
    $('decision').className='box '+(low?'caution':'');
    $('global').innerHTML=right;
    $('value').textContent=fmt(th);
    root.querySelectorAll('[data-act^="set:"]').forEach(x=>x.classList.toggle("selected",Number(x.dataset.act.split(':')[1])===th));
  }
  function analysis(){
    const r=q.groups.C;
    return question()+`<div class="split"><div class="panel"><h2>初答与正式决策</h2><p class="answer">${esc(r.initial)}</p>
      ${note('初答支持分 '+fmt(r.initial_support)+'　 /　 正式阈值 0.000　 /　 '+acts[r.action])}
      ${fold("查看原始精度与历史终答".replace("历史",mode?"本次":"历史"),kv("初答支持分",String(r.initial_support))+'<p>'+esc(r.answer)+'</p>')}
      <div class="flex spread tools"><label for="slider">临时阈值</label><b id="value"></b></div>
      <input type="range" id="slider" min="0" max="1" value="${th}" step=".001">
      <div class="chips">${[0,.4,.5,.6,.7,.8].map(t=>button(t?t.toFixed(1):"恢复 0","set:"+t,"outline small")).join('')}</div>
      ${note("仅当未舍入的初答支持分严格低于阈值时触发。−1 为拒答标记。")}<div id="decision" aria-live="polite"></div></div><div class="panel" id="global"></div></div>
      <div class="tools">${button("查看原答与证据","tab:0")}</div>`;
  }
  function losses(){
    const items=['encoder','reranker','verifier'].map(k=>D.charts.training[k]);
    const colors=['#1762bc','#128171','#b36317'];
    return `<svg viewBox="0 0 520 265" role="img" aria-label="五轮训练损失，详细数据见下表">${[0,.2,.4,.6,.8,1].map(v=>`<path d="M46 ${221-v*200}h440" stroke="#dae3ef"/><text x="10" y="${226-v*200}">${v.toFixed(1)}</text>`).join('')}
      ${items.map((vs,i)=>`<polyline fill="none" stroke="${colors[i]}" stroke-width="3" points="${vs.map(v=>(v.epoch*107-55)+','+(221-v.loss*200)).join(' ')}"/>`+
      vs.map(v=>`<circle cx="${v.epoch*107-55}" cy="${221-v.loss*200}" r="4" fill="${colors[i]}"><title>第 ${v.epoch} 轮　${v.loss.toFixed(5)}</title></circle>`).join('')).join('')}
      ${[1,2,3,4,5].map(i=>`<text x="${i*107-76}" y="251">第 ${i} 轮</text>`).join('')}</svg>`+
      fold("逐轮损失与开发集指标",table(['轮次','投影','重排','校验','英语 R@10','MRR@10'],items[0].map((v,i)=>[v.epoch,...items.map(a=>a[i].loss.toFixed(4)),v.dev.toFixed(4),items[1][i].dev.toFixed(4)])));
  }
  function results(){
    const S=D.summary,T=D.charts,groups=S.groups;
    let s=title(['问答与检索表现','训练与选轮依据','校验器能区分哪些回答？'][section],'正式归档 lite-v5　 /　 训练 300 题　 /　 开发 50 题　 /　 测试 60 题　 /　 B+ 补充复核已完成')+
      '<div class="chips tools">'+['问答与检索','训练与选轮','P0 与 P1 分析'].map((n,j)=>button(n,'section:'+j,j===section?'primary':'outline')).join("")+'</div>';
    if(section===1)return s+`<div class="split"><div class="panel"><h2>每轮训练损失</h2><div class="chips tools">${tag('共享投影')+tag('对比重排','ok')+tag('事实校验','warn')}</div>${losses()}</div>
      <div class="panel"><h2>保留的模型参数</h2>${kv("共享投影","第 1 轮") + note("开发集英语 Recall@10 达 0.9565。")+kv("对比重排","第 4 轮")+note("开发集 MRR@10 达 0.8856。并列保留最早轮次。")+kv("事实校验","固定第 5 轮")}
      <h3>开发集正式阈值　0.000</h3>${note("作答率至少 48%，再优先选取 EM 高、F1 高、调用少的方案。")}
      ${fold('六档开发集结果',table(['阈值','EM','F1','作答率','次/题'],T.dev_gate.grid.map(v=>[v.threshold,fmt(v.EM),fmt(v.F1),pct(v.coverage),v.calls])))}</div></div>
      <div class="panel"><h2>原实验配置</h2>${note("RTX 4090 · PyTorch 2.9.1+cu128 · Transformers 4.57.6 · multilingual-E5-base · Qwen3-8B · 投影 768 → 128 维")}</div>`;
    if(section===2)return s+`<div class="panel"><h2>P0　只对拒答重答，决策会改变吗？</h2>${note('固定历史文本，60 题的触发、处理动作、终答与逻辑调用次数均一致。正式阈值 0 未拦截任何实质初答。')}
      ${fold("查看 60 题的逐题核对",table(["题号","初答","规则动作","归档动作","终答一致","次数一致"],D.decisions.map(v=>{
        const n=D.cases.find(a=>a.qid===v.qid).row;
        return [button(num(n),'case:'+n,'link'),esc(v.initial),acts[v.rule_action],acts[v.recorded_action],v.answer_match==='True'?'是':'否',v.calls_match==='True'?'是':'否'];
      })))}</div><div class="panel"><h2>P1　初答支持分分布</h2>
      ${note('仅纳入 24 条实质初答。事实正确性排除 1 条无法核实的记录。两种标签高度重合，结果仅供探索。')}
      ${table(['分析','正 / 负','正类均值','负类均值','ROC-AUC'],['evidence_label','fact'].map((k,i)=>{const v=S.p1[k];return [i?'事实正确':'证据支持',v.positive_stats.n+' / '+v.negative_stats.n,fmt(v.positive_stats.mean),fmt(v.negative_stats.mean),fmt(v.roc_auc)]}))}
      ${D.cases.filter(a=>a.groups.C.initial_support>=0).sort((a,b)=>a.groups.C.initial_support-b.groups.C.initial_support).map(a=>{
        const c=a.groups.C;return `<button class="dist" data-act="case:${a.row}"><span>${num(a.row)}　${fact[c.fact]}</span><div class="bar"><div class="${c.fact}" style="width:${c.initial_support*100}%"></div></div><b>${fmt(c.initial_support)}</b></button>`;
      }).join("")}</div>`;
    const add=S.bplus;
    return s+`<div class="panel"><h2>同一批 60 题 · 保留两批人工原判</h2>${table(['方案','全题正确率','作答率','作答错误率','正确 / 错误','无法核实 / 拒答','生成次数'],Object.entries(groups).map(([g,v])=>[g+'　'+names[g],pct(v.accuracy),pct(v.coverage),v.wrong+'/'+v.answered+' ('+pct(v.hallucination)+')',v.correct+' / '+v.wrong,v.uncertain+' / '+v.refusals,v.total_calls]))}
      ${note('作答错误率以实质回答数为分母，包含无法核实的回答。A 仅回答两题。该指标不等同于严格的幻觉率。')}
      ${note('原始 B+ 补充汇总未提供 EM、F1 和单批次生成均值。94 次逻辑调用中，仅 34 次为新增生成。')}
      ${fold('词级指标与平均生成耗时',table(['方案','EM','F1','生成耗时 / 题'],Object.entries(groups).map(([g,v])=>[g,fmt(v.EM),fmt(v.F1),v.generation_ms==null?'跨批次，未合计':v.generation_ms.toFixed(2)+' ms'])))}</div>
      <div class="panel"><h2>只给单语 RAG 增加一次重答机会，会怎样？</h2>
      <p>B+ 保留 B 已作答的 ${add.retained} 题，对 ${add.new_calls} 条拒答各重答一次。新增 ${add.new_correct} 题正确、${add.new_wrong} 题错误、${add.new_uncertain} 题无法核实，仍拒答 ${add.still_refused} 题。</p>
      ${note('B+ 答对 33 题，C 答对 31 题。两者调用量接近，检索材料不同。当前结果不足以证明完整方案降低了幻觉。')}
      ${fold('查看同答异判与拒答口径',note('第 56、58 题两组回答相同，事实判定不同。第 31 题回答和证据均相同，支持标签不同。主表保留历史标签。')+
        table(['事实标签情景','B+ 正确','C 正确'],[['保留原判',33,31],['两题统一按本次复核',33,29],['两题统一按历史判法',35,31]])+
        note('第 1、43 题 B+ 和第 43 题 C 仅在拒答句前加 Jibu。若另计为拒答，作答数为 43 和 45，正确数不变。')+
        [56,58,31,43].map(n=>button('对照第 '+n+' 题','pair:'+n,'link')).join('　'))}
      </div>
      <div class="split"><div class="panel"><h2>检索命中与排名</h2>${table(['检索阶段','R@3','R@10','MRR@10'],['baseline','before_reranking','after_reranking'].map((k,i)=>{const v=S.retrieval[k];return [['B / B+ 单语','C 重排前','C 重排后'][i],Math.round(v['R@3']*60)+'/60',Math.round(v['R@10']*60)+'/60',v['MRR@10'].toFixed(4)]}))}
      ${note('每题 1 个标注来源，共 54 个不同来源。两组前三均命中 43 题，仅 B+ 命中 12 题，仅 C 命中 0 题。来源命中不保证片段包含答案。')}</div>
      <div class="panel"><h2>C 组的 36 次重答带来了什么？</h2>${note('13 题答对，6 题答错，3 题无法核实，14 题仍拒答。')}<p>与 B 相比，C 共多答对 7 题，也多答错 9 题。</p><div class="chips">${button("重答成功 · 41","case:41","link")+button("仍拒答 · 02","case:2","link")+button("高分错答 · 28","case:28","link")}</div></div></div>`;
  }
  function form(){
    const zh=draft.lang==='zh', confirmed=zh&&draft.approved&&draft.approved===draft.text;
    const dis=busy?'disabled':'', locked=busy||!online?'disabled':'';
    const cards=Object.entries(D.examples).map(([key,v])=>
      button(`<span>${esc(v.zh)}</span><small lang="sw">${esc(v.sw)}</small>`,'example:'+key,'example',
        `aria-pressed="${draft.example===key&&draft.text.trim()===v.sw}" ${dis}`)).join('');
    return title(online?'向应用库提问':'实时问答表单预览',online?'应用库含训练、开发和测试资料。试用结果不计入正式实验。':'当前为离线预览，仅可选题和编辑。连接云端实时服务后才能翻译和提问。')+
      `<section class="panel examples"><h2>从双语示例开始</h2>
      ${note('选择示例只会填入斯语问题。可编辑后再提交，系统将实时检索并生成回答。')}
      <div class="samplegrid">${cards}</div></section>
      <section class="panel compose"><div class="chips">
      ${button("斯瓦希里语","lang:sw",!zh?'primary':'outline',dis+' aria-pressed="'+!zh+'"')+button("中文辅助 · 实验性","lang:zh",zh?'primary':'outline',dis+' aria-pressed="'+zh+'"')}
      ${online?button('检查实时环境','check','link',dis):''}</div>
      ${extra?note(esc(extra)):''}
      ${zh?note('先翻译，再核对人名、数字和所问关系。模型可能误译，如无法核实，可选择上方双语示例。'):''}
      <label for="prompt">${zh?'中文问题':'斯瓦希里语问题'}</label>
      <small id="origin" aria-live="polite"></small>
      <textarea id="prompt" maxlength="600" rows="2" lang="${zh?'zh':'sw'}" placeholder="${zh?'请输入中文问题':'直接输入斯语，或选择上方示例'}" ${dis}>${esc(draft.text)}</textarea>
      ${confirmed?`<div class="box ${draft.tr.issues.length?'caution':''}" role="status">${draft.tr.issues.length?'译文未通过检查，尚未检索。'+esc(draft.tr.issues.join('、'))+'。请手动填写译文，或选择上方示例。':'请核对后再发送。'} 翻译调用 ${draft.tr.translation_calls} 次。</div>
      ${fold('查看翻译尝试',draft.tr.attempts.map((v,i)=>kv('第 '+(i+1)+' 次',v.ms+' ms')+note(esc(v.output||'未返回译文'))+note(esc(v.issues?.join('、')||v.error||'检查通过'))).join(''))}
      <label for="translated">斯语译文 · 可手动修正</label><textarea id="translated" lang="sw" rows="2" maxlength="600" ${dis}>${esc(draft.translated)}</textarea>`:''}
      <div class="chips">${button(zh?(confirmed?'确认译文并提问':'翻译为斯瓦希里语'):'开始提问',zh&&!confirmed?'translate':'ask','primary',locked)}
      ${confirmed?button('重新翻译','translate','outline',locked):''}
      ${button('清空','reset','outline',dis)}</div></section>`;
  }
  function origin(){
    if(!$('origin'))return;
    const sample=D.examples[draft.example],same=sample&&sample.sw===draft.text.trim();
    $('origin').textContent=sample?(same?'示例释义 · '+sample.zh:'示例已修改，按当前斯语提问'):'';
    root.querySelectorAll('.example').forEach(b=>b.setAttribute('aria-pressed',String(!!same&&b.dataset.act==='example:'+draft.example)));
  }
  function render(scroll=false){
    let content=tab===3?results():!q?tab===0?(mode?form():home()):title(tabs[tab])+`<div class="panel">${note(mode?'请先完成实时问答。':'请先选择一道历史题。')}${button(mode?'输入问题':'选择题目','tab:0','primary')}</div>`:tab===0?detail():tab===1?compare():analysis();
    root.innerHTML='<style>'+D.css+'</style>'+head()+'<main class="wrap" id="content">'+
      (busy?`<div class="box flex spread" role="status">${esc(busy)}${button("取消等待","cancel")}</div>`:'')+
      (err?`<div role="alert" class="box caution">${esc(err)}</div>`:'')+content+'</main>';
    origin();
    if(tab===2&&q)simulate();
    if(tab===3)root.querySelectorAll('summary').forEach(e=>{if(saveOpen.includes(e.textContent))e.parentNode.open=true});
    if(scroll)window.scrollTo(0,0);
  }
  function stop(){
    version++;if(controller)controller.abort();busy='';err='';
  }
  async function call(op,data,done,message){
    if(busy||!online)return;
    const id=++version;controller=new AbortController();
    busy=message;err="";render();
    root.querySelector('[role=status]')?.scrollIntoView({block:'nearest'});
    const timer=setTimeout(()=>{if(version===id){stop();err="等待超时，后台可能仍在执行。请稍后检查环境。";render()}},600000);
    try{
      const res=await fetch('./lite/run',{method:'POST',headers:{'Content-Type':'application/json','X-CLrag':'v5'},body:JSON.stringify({op,...data}),signal:controller.signal});
      const result=await res.json();
      if(id!==version)return;
      if(!res.ok)throw Error(result.error||"服务不可用");
      done(result);
    }catch(e){if(id===version)err="本次请求未完成。"+e.message}
    finally{clearTimeout(timer);if(id===version){busy='';render(op==='ask'&&!!q);if(op==='translate'&&!err)$('translated')?.scrollIntoView({block:'center'});if(err)root.querySelector('[role=alert]')?.scrollIntoView({block:'center'})}}
  }
  root.addEventListener('input',ev=>{
    const e=ev.target;
    if(e.id==='search'){search=e.value;$('list').innerHTML=matches()}
    if(e.id==='slider'){th=Number(e.value);simulate()}
    if(e.id==='translated')draft.translated=e.value;
    if(e.id==='prompt'){
      draft.text=e.value;
      origin();
      if(draft.approved){const pos=e.selectionStart;draft.approved=draft.translated="";render();$('prompt').focus();$('prompt').setSelectionRange(pos,pos)}
    }
  });
  root.addEventListener('click',ev=>{
    const b=ev.target.closest('[data-act]');if(!b)return;
    const [a,k]=b.dataset.act.split(':');
    if(tab===3)saveOpen=Array.from(root.querySelectorAll('details[open] summary')).map(e=>e.textContent);
    if(a==='cancel'){stop();err="已取消等待。已提交的计算可能仍在后台完成，迟到的响应不会替换新问题。";render();return}
    if(busy&&['live','history','back','case','reset'].includes(a))stop();
    if(busy)return;
    err="";
    if(a==='clear'){search='';render();$('search').focus();return}
    if(a==='live'||a==='history'||a==='back'){
      if(a!=='back')mode=a==='live';
      if(a!=='back')draft=emptyDraft();
      tab=0;q=null;th=0;extra='';
    }
    if(a==='tab')tab=Number(k);
    if(a==='section')section=Number(k);
    if(a==='toggle')showA=!showA;
    if(a==='plus')showPlus=!showPlus;
    if(a==='pair'){q=pick(k);mode=false;th=0;showPlus=true;tab=1}
    if(a==='case'||a==='keep'){
      q=pick(k);mode=false;
      if(a==='case'){th=0;tab=0}else tab=2;
    }
    if(a==='set'){th=Number(k);$('slider').value=th;simulate();return}
    if(a==='example'){
      draft={...emptyDraft(),text:D.examples[k].sw,example:k};extra='';
      render();$('prompt').focus();return;
    }
    if(a==='lang'&&k===draft.lang){$('prompt').focus();return;}
    if(a==='lang'||a==='reset'){
      draft=emptyDraft(k||draft.lang);extra='';render();$('prompt').focus();return;
    }
    if(a==='check'){extra='';return call('check',{},x=>extra=x.message,'正在检查路径和版本…')}
    if(a==='translate'||a==='ask'){
      const text=draft.text.trim(),zh=draft.lang==='zh';
      if(!text){err="请输入问题。";render();return}
      if(a==='translate'){
        draft.approved=draft.translated='';draft.tr=null;
        return call('translate',{text},x=>{draft.approved=draft.text;draft.translated=x.text;draft.tr=x},'正在翻译问题，请稍候…');
      }
      if(zh&&(!draft.translated.trim()||draft.approved!==draft.text)){err="请先确认非空的斯语译文。";render();return}
      return call("ask",{text,lang:draft.lang,example_id:draft.example,id:zh?draft.tr.id:undefined,sw:zh?draft.translated.trim():text},x=>{q=x;th=0;tab=0;draft.approved=draft.translated='';draft.tr=null},'正在准备索引、检索证据并生成回答。首次加载可能较慢…');
    }
    if(a==='run')return call("compare",{id:q.id,group:k},x=>q.groups[k]=x,'正在执行 '+k+' 组…');
    if(a==='zh')return call("chinese",{id:q.id,group:k},x=>{q.groups[k].chinese=x.text;q.groups[k].translation=x},'正在翻译本组回答…');
    if(a==='retry')return call("retry",{id:q.id,threshold:th},x=>q.trial=x,'按临时阈值检查重答…');
    render(true);
  });
  render();
}
