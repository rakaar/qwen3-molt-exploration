const chapters = [
  {
    slug: "bottle", nav: "Bottle or contents?", title: "Where is the bottle in the sentence?",
    lead: "Keep the adjective. On the right, add just two words before the measured token.",
    cases: [
      ["refillable", "She packed", "On the left, “bottle” would complete “a refillable water bottle.” On the right, the bottle is already named. Now “water” tells us what it contains. Adding “bottle of” switched the gate off.", "Across 16 carrying or buying sentences, all 16 fired with “a refillable water.” All 16 switched off with “a refillable bottle of water.” In 128 more varied passages, the counts were 101 on and 15 on, respectively."],
      ["reusable", "He brought", "The same change works with “reusable.” The word describes the container in both readings. Naming that container before “water” changes the gate.", "All 16 short sentences fired with “a reusable water,” and all 16 stayed off with “a reusable bottle of water.” In the 128 varied passages, the counts were 109 on and 17 on."],
      ["clean", "The volunteer carried", "“Clean” can describe either the container or its contents. Even with that adjective held fixed, inserting “bottle of” switches the gate off here.", "Across the 16 short sentences, 16 fired on the left and zero on the right. In the 128 varied passages, 65 fired on the left and 9 on the right."]
    ]
  },
  {
    slug: "remove", nav: "Remove an adjective", title: "Was the adjective doing the work?",
    lead: "Delete one word from a real conversation. Compare the two examples to see both outcomes.",
    cases: [
      ["camping", "Remove “refillable”", "Both gates are on. The source continued with “bottle,” and “Bring a water…” still points toward an item someone could carry. In this passage, the adjective was unnecessary for firing.", "All 248 naturally sampled “refillable water” or “reusable water” occurrences fired. Deleting the adjective kept all 248 on. They came from 241 conversations, and 245 continued with “bottle” or “bottles.”"],
      ["laundry", "Remove “cold”", "Here, removing “cold” turns the gate on. Both versions still describe washing polyester. Even when the everyday meaning barely changes, one word can move the gate across its cutoff.", "Of 146 natural passages where “cold” could be removed while preserving every other token, 20 switched on and none switched off. The other 126 kept their original state."]
    ]
  },
  {
    slug: "insert", nav: "Add an adjective", title: "Which word can turn the title on?",
    lead: "Return to “Dead in the Water” from the original fixed-expression card. Insert one adjective into that same title.",
    cases: [
      ["title-local", "Add “Local”", "The original title gives zero. Inserting “Local” turns the gate on. This edit also disrupts the familiar expression, so the pair shows sensitivity to wording without isolating the reason for the switch.", "In the original card, nine of ten fixed expressions had a zero gate. At least one direct modifier insertion turned five of those nine on."],
      ["title-global", "Add “Global”", "“Global” also turns the gate on, almost as strongly as “Local.” Both edits break up the same title. There is no special requirement for the word “Local” here.", "In 128 separate matched passages, “a global water” fired 91 times and “a local water” fired 96 times."],
      ["title-cold", "Add “Cold”", "“Cold” also breaks up the title, yet the gate stays off. Disrupting a fixed expression is insufficient by itself. Which adjective you insert matters.", "In 128 separate matched passages, “a cold water” fired 37 times and “a local water” fired 96 times. Replacing cold with local switched 59 on and zero off."]
    ]
  },
  {
    slug: "recipe", nav: "List or sentence?", title: "Literal water can fire in a list.",
    lead: "Keep the ingredients, their order, and the final quantity. Change how the recipe presents them.",
    cases: [
      ["rice", "Rice and salt", "Both versions end with exactly “2 cups of water.” As a list entry it fires. As the end of a cooking instruction it stays off. A noun such as “bottle” is unnecessary here. The heading, punctuation, and sentence structure change together.", "Across 48 matched ingredient lists, all 48 fired. Across the 48 sentence versions, one fired. In untouched conversations, 25 of 27 comparable bulleted measures fired."],
      ["flour", "The exception", "This is the one cooking sentence that still fired. The list-to-sentence edit reduced the gate here, but the score stayed above the cutoff. A recipe written as a sentence can still activate the feature.", "The sole firing sentence used flour, yeast, and half a cup of water. All eight ingredient sets and three amounts were tested with and without “of.”"]
    ]
  },
  {
    slug: "copy", nav: "Test the bottle rule", title: "Is expecting “bottle” enough?",
    lead: "Qwen is asked to copy entry A exactly. Swap the two entries and stop both answers at the identical token in “Answer: water.”",
    cases: [
      ["copy-bottle", "Copy “water bottle”", "On the left Qwen is virtually certain the next token is “bottle,” yet the gate is zero. Compare that with the first chapter, where “She packed a refillable water” strongly predicted “bottle” and fired. The copying task supplies another way to get the word right.", "In ordinary held-out text, all 40 cases giving bottle(s) at least 50% probability fired. In the 18 bottle-copy prompts, Qwen gave “bottle” over 99.999% each time, while only 5 fired. The 40 natural cases cover just 40 of 767 total firings."],
      ["copy-quality", "Copy “water quality”", "Qwen likewise knows when to copy “quality.” Its next-token guess changes from a noun to a period while the gate stays at zero on both sides.", "All 18 compound-copy prompts for “water quality” assigned over 99.999% probability to “quality.” None fired."]
    ]
  },
  {
    slug: "layer", nav: "Inside the model", title: "Can a gate change with identical text?",
    lead: "Both columns now use the very same “cold water” input. On the right, swap one internal vector at “water” for the vector computed from “local water” in the same passage.",
    cases: [
      ["patch-driver", "Swap layer 28", "Both inputs still read “cold water.” Borrowing the layer-28 MLP output from the “local” version was enough to turn the gate on here. This identifies one contributor to the adjective effect.", "In 39 held-out pairs where local fired and cold stayed off, this swap turned 11 cold cases on. Across all 96 held-out pairs, it raised the raw score by 0.20 on average."],
      ["patch-control", "Swap layer 9", "Repeat the same swap at a comparison layer. This example stays off. A layer’s contribution can move the raw score without taking it over the firing cutoff.", "The layer-9 control turned 3 of the same 39 cases on. Layer 28 was selected using 32 different conversations before testing these pairs."]
    ]
  }
];

const changed = {
  refillable: ["", "bottle of"], reusable: ["", "bottle of"], clean: ["", "bottle of"],
  camping: ["refillable", ""], laundry: ["cold", ""],
  "title-local": ["", "Local"], "title-global": ["", "Global"], "title-cold": ["", "Cold"]
};
const byId = id => document.getElementById(id);
const escapeHTML = s => String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const heat = value => 'hsl(158 57% '+(92 - 9 * Math.min(3,value))+'%)';
function prediction(side) {
  if (side.guess === undefined) return "";
  const labels = {".":"period",",":"comma","\n":"line break","\n\n":"blank line"};
  const token = labels[side.guess] ?? ('“'+side.guess.trim()+'”');
  const fraction = side.prob >= .99999 ? ">99.999%" : (side.prob * 100).toFixed(1)+"%";
  return '<p class="guess">Next guess · '+escapeHTML(token)+' ('+escapeHTML(fraction)+')</p>';
}
function card(s, edit, index) {
  const target = s.text.match(/water$/i)[0];
  let before = escapeHTML(s.text.slice(0,-target.length));
  if (edit) before=before.replace(escapeHTML(edit),'<span class="edit">'+escapeHTML(edit)+'</span>');
  const prompt = s.prompt ? '<pre class="prompt">'+escapeHTML(s.prompt)+'</pre>' : "";
  return '<section class="case '+(s.gate>0?'on':'off')+'" aria-label="'+(index?'Right':'Left')+' comparison" style="--heat:'+heat(s.gate)+'"><div class="casehead"><span>'+escapeHTML(s.label)+'</span><span class="status">'+(s.gate>0?'ON':'OFF')+'</span></div><div class="passage">'+prompt+'<blockquote class="quote">'+(s.excerpt&&!s.prompt?'<span class="ellipsis">… </span>':'')+before+'<mark class="water">'+target+'</mark></blockquote></div><div class="reading"><div class="reading-line"><span class="meterlabel">Gate at water</span><strong class="value">'+s.gate.toFixed(2)+'</strong></div><div class="track" aria-hidden="true"><div style="width:'+Math.min(s.gate/3*100,100)+'%"></div></div>'+prediction(s)+'</div></section>';
}
function titleHeat(s) {
  if (!s.tokens) return "";
  return '<p>'+escapeHTML(s.label)+' · '+s.tokens.map(t=>'<span title="Gate '+t.gate.toFixed(3)+'" style="background:'+(t.gate?heat(t.gate):'#e8eeeb')+'">'+escapeHTML(t.text)+'</span>').join('')+'</p>';
}
let state;
function readRoute() {
  const [slug,key] = location.hash.slice(1).split('/');
  const n=chapters.findIndex(c=>c.slug===slug);
  const step=n<0?0:n;
  const v=chapters[step].cases.findIndex(row=>row[0]===key);
  return {step,variant:v<0?0:v};
}
function move(step, variant=0) {
  const c=chapters[step]; location.hash=c.slug+'/'+c.cases[variant][0];
}
function render() {
  const old=state;
  state=readRoute();
  const {step,variant}=state;
  const c=chapters[step], [key,,lesson,aggregate]=c.cases[variant], sides=measurements[key];
  byId("chapters").innerHTML=chapters.map((ch,i)=>'<a href="#'+ch.slug+'" '+(i===step?'aria-current="step"':'')+'><span class="num">'+(i+1)+'</span>'+escapeHTML(ch.nav)+'</a>').join('');
  byId("content").innerHTML='<div class="step">Comparison '+(step+1)+' of '+chapters.length+'</div><h2 class="heading">'+escapeHTML(c.title)+'</h2><p class="lead">'+escapeHTML(c.lead)+'</p><div class="variantbar" role="group" aria-label="Choose a measured example">'+c.cases.map(([id,label],i)=>'<button type="button" data-example="'+i+'" aria-pressed="'+(variant===i)+'">'+escapeHTML(label)+'</button>').join('')+'</div><div class="cards">'+sides.map((s,i)=>card(s,changed[key]?.[i],i)).join('')+'</div><section class="finding"><h3>What changed?</h3><p>'+escapeHTML(lesson)+'</p></section><p class="sample">'+escapeHTML(aggregate)+'</p><details class="method"><summary>Measurement details</summary><p>The gate equals the raw score above 0.54485 and is zero at or below the exact cutoff. Both bars use a scale of 0 to 3. Highlighting marks the measured water token. An ellipsis marks an excerpt from a longer input.</p><ol>'+sides.map(s=>'<li>'+escapeHTML(s.label)+' · raw '+s.raw.toFixed(5)+' · '+escapeHTML(s.source)+' · '+escapeHTML(s.id)+'</li>').join('')+'</ol>'+sides.map(titleHeat).join('')+'</details>';
  if(step===chapters.length-1) {
    const conclusion=document.createElement("section");
    conclusion.className="conclusion";
    conclusion.innerHTML="<h3>What can we predict?</h3><p>In the sampled carrying and shopping contexts, “water” often fired as the first word of an item name. A recipe list gave it a second way to fire. The copying examples showed how Qwen could confidently predict the same next word with the gate off. Each claim depends on the surrounding passage and the task.</p>";
    byId("content").append(conclusion);
  }
  byId("prev").disabled=step===0;
  byId("next").textContent=step===chapters.length-1?"Back to the first pair":"Next comparison";
  byId("progress").textContent=(step+1)+" / "+chapters.length;
  if(old && old.step!==step) {
    byId("experiment").focus({preventScroll:true});
    if (byId("experiment").getBoundingClientRect().top<0 || matchMedia("(max-width:850px)").matches)
      byId("experiment").scrollIntoView({block:"start"});
  } else if(old) {
    byId("content").querySelector('[aria-pressed="true"]').focus({preventScroll:true});
  }
}
byId("content").addEventListener("click",e=>{
  const button=e.target.closest("button[data-example]");
  if(button) move(state.step,Number(button.dataset.example));
});
byId("prev").onclick=()=>move(state.step-1);
byId("next").onclick=()=>move((state.step+1)%chapters.length);
window.addEventListener("hashchange",render);
render();
