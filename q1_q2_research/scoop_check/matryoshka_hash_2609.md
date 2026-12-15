[Skip to main content](https://arxiv.org/abs/2609.07276#content)
![](https://static.arxiv.org/static/design-system/latest/logos/smileybones.svg)Support arXiv on #GivingTuesday to keep science open and free for researchers everywhere.[Give Today!](https://www.zeffy.com/en-US/donation-form/give-to-arxiv-on-giving-tuesday)Dismiss announcement
[](https://arxiv.org/IgnoreMe) [ ![archive](https://static.arxiv.org/static/design-system/latest/logos/arxiv-logo.svg) ](https://arxiv.org/) [ Search ](https://arxiv.org/search) [Submit](https://arxiv.org/submit) [Donate](https://info.arxiv.org/about/donate.html) [Log in](https://arxiv.org/login)
Search arXiv
Press Enter to search · [Advanced search](https://arxiv.org/search/advanced)
# Computer Science > Information Retrieval
**arXiv:2609.07276** (cs) 
[Submitted on 7 Sep 2026 ([v1](https://arxiv.org/abs/2609.07276v1)), last revised 30 Oct 2026 (this version, v2)]
#  Title:Matryoshka Hash Representations for Model-Aware Compact Semantic Retrieval
Authors:[Peichun Hua](https://arxiv.org/search/cs?searchtype=author&query=Hua,+P), [Yunming Xiao](https://arxiv.org/search/cs?searchtype=author&query=Xiao,+Y)
View a PDF of the paper titled Matryoshka Hash Representations for Model-Aware Compact Semantic Retrieval, by Peichun Hua and Yunming Xiao
[View PDF](https://arxiv.org/pdf/2609.07276) [HTML (experimental)](https://arxiv.org/html/2609.07276v2)
> Abstract:Retrieval-augmented generation (RAG) depends on dense retrieval: each document is stored as a learned vector, and queries are answered by nearest-neighbor search. Keeping one full-precision vector per document dominates index cost at corpus scale, so systems replace each vector with a short code of a few bytes (quantization). Standard quantizers such as product quantization (PQ) pick the code that best reconstructs the original vector, but reconstruction is only a proxy for retrieval: at a few bytes per document, a model-aware code trained on the retriever's ranking signal uses the budget better. A single code is even more useful if its short prefixes are each directly searchable, letting a deployment set its efficiency-quality operating point without re-encoding the corpus. But training all prefixes under one objective makes the early bits a compromise across budgets: short codes improve while the full-width code degrades. Binary codes sharpen the conflict, since a gradient step either flips a stored bit or leaves it unchanged. We introduce Matryoshka Hash Representations (MHR), a two-stage procedure that separates full-width training from prefix organization. MHR first learns a longer binary code, then freezes the model and trains zero-initialized residual code adaptors for directly searchable prefixes. Documents are stored at one bit per coordinate, queries keep continuous logits as in PQ, and search runs on FAISS FastScan. Trained on MS MARCO and zero-shot transferred to seven BEIR datasets, one MHR code reaches 0.502 NDCG@10 at 16 bytes and 0.556 at 32 bytes, against 0.404 and 0.524 for the best compact baselines; the gains hold across training seeds, on all 13 public BEIR datasets, and against off-the-shelf binary Matryoshka embeddings with stronger backbones. The same code also helps shortlist candidates for reranking and prune low-storage graph indexes such as LEANN.   
| Comments:  | 12 pages, 2 figures, 12 tables  |  
| --- | --- |  
| Subjects:  |  Information Retrieval (cs.IR); Artificial Intelligence (cs.AI); Machine Learning (cs.LG)  |  
| Cite as:  | [arXiv:2609.07276](https://arxiv.org/abs/2609.07276) [cs.IR]  |  
|   | (or  [arXiv:2609.07276v2](https://arxiv.org/abs/2609.07276v2) [cs.IR] for this version)   |  
|   |  <https://doi.org/10.48550/arXiv.2609.07276> Focus to learn more arXiv-issued DOI via DataCite  |  
## Submission history
From: Peichun Hua [[view email](https://arxiv.org/show-email/860ec639/2609.07276)]   
**[[v1]](https://arxiv.org/abs/2609.07276v1)** Mon, 7 Sep 2026 09:38:28 UTC (347 KB)  
**[v2]** Fri, 30 Oct 2026 18:27:58 UTC (353 KB)  

Full-text links:
## Access Paper:
View a PDF of the paper titled Matryoshka Hash Representations for Model-Aware Compact Semantic Retrieval, by Peichun Hua and Yunming Xiao
  * [View PDF](https://arxiv.org/pdf/2609.07276)
  * [HTML (experimental)](https://arxiv.org/html/2609.07276v2)
  * [TeX Source ](https://arxiv.org/src/2609.07276)


[view license](http://arxiv.org/licenses/nonexclusive-distrib/1.0/ "Rights to this article")
### Additional Features
  * [Audio Summary](https://arxiv.org/audio/2609.07276)


### Current browse context:
cs.IR
[< prev](https://arxiv.org/prevnext?id=2609.07276&function=prev&context=cs.IR "previous in cs.IR \(accesskey p\)") |  [next >](https://arxiv.org/prevnext?id=2609.07276&function=next&context=cs.IR "next in cs.IR \(accesskey n\)")   

[new](https://arxiv.org/list/cs.IR/new) |  [recent](https://arxiv.org/list/cs.IR/recent) | [2026-09](https://arxiv.org/list/cs.IR/2026-09)
Change to browse by: 
[cs](https://arxiv.org/abs/2609.07276?context=cs)  
[cs.AI](https://arxiv.org/abs/2609.07276?context=cs.AI)  
[cs.LG](https://arxiv.org/abs/2609.07276?context=cs.LG)  

### References & Citations
  * [SciX](https://scixplorer.org/abs/arXiv:2609.07276)
  * [Google Scholar](https://scholar.google.com/scholar_lookup?arxiv_id=2609.07276)
  * [Semantic Scholar](https://api.semanticscholar.org/arXiv:2609.07276)


export BibTeX citation Loading...
## BibTeX formatted citation
×
loading...
Data provided by: 
### Bookmark
[ ![BibSonomy](https://arxiv.org/static/browse/0.3.4/images/icons/social/bibsonomy.png) ](http://www.bibsonomy.org/BibtexHandler?requTask=upload&url=https://arxiv.org/abs/2609.07276&description=Matryoshka%20Hash%20Representations%20for%20Model-Aware%20Compact%20Semantic%20Retrieval "Bookmark on BibSonomy") [ ![Reddit](https://arxiv.org/static/browse/0.3.4/images/icons/social/reddit.png) ](https://reddit.com/submit?url=https://arxiv.org/abs/2609.07276&title=Matryoshka%20Hash%20Representations%20for%20Model-Aware%20Compact%20Semantic%20Retrieval "Bookmark on Reddit")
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
[Which authors of this paper are endorsers?](https://arxiv.org/auth/show-endorsers/2609.07276) | [Disable MathJax](javascript:setMathjaxCookie\(\)) ([What is MathJax?](https://info.arxiv.org/help/mathjax.html)) 
We gratefully acknowledge support from our [**major funders**](https://info.arxiv.org/about/major_funders.html), [**member institutions**](https://info.arxiv.org/about/ourmembers.html) , , and all contributors. 
[About](https://info.arxiv.org/about) · [Help](https://info.arxiv.org/help) · [Contact](https://info.arxiv.org/help/contact.html) · [Subscribe](https://info.arxiv.org/help/subscribe.html) · [Copyright](https://info.arxiv.org/help/license/index.html) · [Privacy](https://info.arxiv.org/help/policies/privacy_policy.html) · [Accessibility](https://info.arxiv.org/help/web_accessibility.html) · [Operational Status (opens in new tab)](https://status.arxiv.org/)
