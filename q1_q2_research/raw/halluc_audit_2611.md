[Skip to main content](https://arxiv.org/abs/2611.17339#content)
![](https://static.arxiv.org/static/design-system/latest/logos/smileybones.svg)Support arXiv on #GivingTuesday to keep science open and free for researchers everywhere.[Give Today!](https://www.zeffy.com/en-US/donation-form/give-to-arxiv-on-giving-tuesday)Dismiss announcement
[](https://arxiv.org/IgnoreMe) [ ![archive](https://static.arxiv.org/static/design-system/latest/logos/arxiv-logo.svg) ](https://arxiv.org/) [ Search ](https://arxiv.org/search) [Submit](https://arxiv.org/submit) [Donate](https://info.arxiv.org/about/donate.html) [Log in](https://arxiv.org/login)
Search arXiv
Press Enter to search · [Advanced search](https://arxiv.org/search/advanced)
# Computer Science > Artificial Intelligence
**arXiv:2611.17339** (cs) 
[Submitted on 31 Aug 2026]
#  Title:Does the Ranking Hold? A Practitioner-Facing Audit of Hallucination Detectors on Small, Quantized, On-Device LLMs
Authors:[Shubhra Mittal](https://arxiv.org/search/cs?searchtype=author&query=Mittal,+S), [Gaurav Naresh Mittal](https://arxiv.org/search/cs?searchtype=author&query=Mittal,+G+N)
View a PDF of the paper titled Does the Ranking Hold? A Practitioner-Facing Audit of Hallucination Detectors on Small, Quantized, On-Device LLMs, by Shubhra Mittal and Gaurav Naresh Mittal
[View PDF](https://arxiv.org/pdf/2611.17339)
> Abstract:Hallucination detection for large language models is dominated by methods evaluated on 7B-70B research models with abundant sampling budgets and exact-match or ROUGE correctness labels. The small models practitioners actually ship on-device, Phi-3-mini, Llama-3.2-3B-Instruct, Qwen2.5-3B-Instruct, and Gemma-2-2B-Instruct, typically at 4-bit precision, sit outside this evidence base. We present a reproducible one-GPU audit of four detectors spanning three paradigms: length-normalized token-margin calibration, a lexical n-gram baseline, and two sampling-based consistency methods (semantic entropy and SelfCheckGPT-NLI) on two small open instruction-tuned models (Llama-3.2-3B-Instruct and Qwen2.5-3B-Instruct) loaded at 4-bit NF4 quantization on a single Colab T4 GPU, evaluated on closed-book TriviaQA. Cross-model ranking transfer is poor: Spearman rho is -0.80 and Kendall tau-b is -0.667, meaning the detector ranking actively inverts between the two models, and the cheap lexical baseline is statistically indistinguishable from the sampling-based consistency detectors on both models under bootstrap 95 percent confidence intervals. As a second, methodological contribution, we show that the standard token-overlap-to-multiple-choice correctness labeler for TruthfulQA-Generation produces near-chance AUROC (0.46-0.59) for all four detectors on both models, a labeler failure, not a detector failure, since the same detectors reach 0.69-0.89 AUROC on TriviaQA under the identical pipeline. We release the harness, prompts, and per-item scores and frame the detector choice explicitly as a fairness-of-error-rates allocation problem for practitioners deploying on resource-constrained, on-device hardware.   
| Subjects:  |  Artificial Intelligence (cs.AI)  |  
| --- | --- |  
| Cite as:  | [arXiv:2611.17339](https://arxiv.org/abs/2611.17339) [cs.AI]  |  
|   | (or  [arXiv:2611.17339v1](https://arxiv.org/abs/2611.17339v1) [cs.AI] for this version)   |  
|   |  <https://doi.org/10.48550/arXiv.2611.17339> Focus to learn more arXiv-issued DOI via DataCite  |  
## Submission history
From: Shubhra Mittal [[view email](https://arxiv.org/show-email/3caf7e3e/2611.17339)]   
**[v1]** Mon, 31 Aug 2026 19:11:30 UTC (217 KB)  

Full-text links:
## Access Paper:
View a PDF of the paper titled Does the Ranking Hold? A Practitioner-Facing Audit of Hallucination Detectors on Small, Quantized, On-Device LLMs, by Shubhra Mittal and Gaurav Naresh Mittal
  * [View PDF](https://arxiv.org/pdf/2611.17339)


[ ![license icon](https://arxiv.org/icons/licenses/by-4.0.png) view license ](http://creativecommons.org/licenses/by/4.0/ "Rights to this article")
### Additional Features
  * [Audio Summary](https://arxiv.org/audio/2611.17339)


### Current browse context:
cs.AI
[< prev](https://arxiv.org/prevnext?id=2611.17339&function=prev&context=cs.AI "previous in cs.AI \(accesskey p\)") |  [next >](https://arxiv.org/prevnext?id=2611.17339&function=next&context=cs.AI "next in cs.AI \(accesskey n\)")   

[new](https://arxiv.org/list/cs.AI/new) |  [recent](https://arxiv.org/list/cs.AI/recent) | [2026-11](https://arxiv.org/list/cs.AI/2026-11)
Change to browse by: 
[cs](https://arxiv.org/abs/2611.17339?context=cs)  

### References & Citations
  * [SciX](https://scixplorer.org/abs/arXiv:2611.17339)
  * [Google Scholar](https://scholar.google.com/scholar_lookup?arxiv_id=2611.17339)
  * [Semantic Scholar](https://api.semanticscholar.org/arXiv:2611.17339)


export BibTeX citation Loading...
## BibTeX formatted citation
×
loading...
Data provided by: 
### Bookmark
[ ![BibSonomy](https://arxiv.org/static/browse/0.3.4/images/icons/social/bibsonomy.png) ](http://www.bibsonomy.org/BibtexHandler?requTask=upload&url=https://arxiv.org/abs/2611.17339&description=Does%20the%20Ranking%20Hold?%20A%20Practitioner-Facing%20Audit%20of%20Hallucination%20Detectors%20on%20Small,%20Quantized,%20On-Device%20LLMs "Bookmark on BibSonomy") [ ![Reddit](https://arxiv.org/static/browse/0.3.4/images/icons/social/reddit.png) ](https://reddit.com/submit?url=https://arxiv.org/abs/2611.17339&title=Does%20the%20Ranking%20Hold?%20A%20Practitioner-Facing%20Audit%20of%20Hallucination%20Detectors%20on%20Small,%20Quantized,%20On-Device%20LLMs "Bookmark on Reddit")
Bibliographic Tools
# Bibliographic and Citation Tools
Bibliographic Explorer Toggle
Bibliographic Explorer _([What is the Explorer?](https://info.arxiv.org/labs/showcase.html#arxiv-bibliographic-explorer))_
Connected Papers Toggle
Connected Papers _([What is Connected Papers?](https://www.connectedpapers.com/about))_
Litmaps Toggle
Litmaps _([What is Litmaps?](https://www.litmaps.co/))_
scite.ai Toggle
scite Smart Citations _([What are Smart Citations?](https://www.scite.ai/))_
Code, Data, Media
# Code, Data and Media Associated with this Article
alphaXiv Toggle
alphaXiv _([What is alphaXiv?](https://alphaxiv.org/))_
Links to Code Toggle
CatalyzeX Code Finder for Papers _([What is CatalyzeX?](https://www.catalyzex.com))_
DagsHub Toggle
DagsHub _([What is DagsHub?](https://dagshub.com/))_
GotitPub Toggle
Gotit.pub _([What is GotitPub?](http://gotit.pub/faq))_
Huggingface Toggle
Hugging Face _([What is Huggingface?](https://huggingface.co/huggingface))_
ScienceCast Toggle
ScienceCast _([What is ScienceCast?](https://sciencecast.org/welcome))_
Demos
# Demos
Replicate Toggle
Replicate _([What is Replicate?](https://replicate.com/docs/arxiv/about))_
Spaces Toggle
Hugging Face Spaces _([What is Spaces?](https://huggingface.co/docs/hub/spaces))_
Spaces Toggle
TXYZ.AI _([What is TXYZ.AI?](https://txyz.ai))_
Related Papers
# Recommenders and Search Tools
Link to Influence Flower
Influence Flower _([What are Influence Flowers?](https://influencemap.cmlab.dev/))_
Core recommender toggle
CORE Recommender _([What is CORE?](https://core.ac.uk/services/recommender))_
  * Author
  * Venue
  * Institution
  * Topic


About arXivLabs 
# arXivLabs: experimental projects with community collaborators
arXivLabs is a framework that allows collaborators to develop and share new arXiv features directly on our website.
Both individuals and organizations that work with arXivLabs have embraced and accepted our values of openness, community, excellence, and user data privacy. arXiv is committed to these values and only works with partners that adhere to them.
Have an idea for a project that will add value for arXiv's community? [**Learn more about arXivLabs**](https://info.arxiv.org/labs/index.html).
[Which authors of this paper are endorsers?](https://arxiv.org/auth/show-endorsers/2611.17339) | [Disable MathJax](javascript:setMathjaxCookie\(\)) ([What is MathJax?](https://info.arxiv.org/help/mathjax.html)) 
We gratefully acknowledge support from our [**major funders**](https://info.arxiv.org/about/major_funders.html), [**member institutions**](https://info.arxiv.org/about/ourmembers.html) , , and all contributors. 
[About](https://info.arxiv.org/about) · [Help](https://info.arxiv.org/help) · [Contact](https://info.arxiv.org/help/contact.html) · [Subscribe](https://info.arxiv.org/help/subscribe.html) · [Copyright](https://info.arxiv.org/help/license/index.html) · [Privacy](https://info.arxiv.org/help/policies/privacy_policy.html) · [Accessibility](https://info.arxiv.org/help/web_accessibility.html) · [Operational Status (opens in new tab)](https://status.arxiv.org/)
