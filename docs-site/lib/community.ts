const repo = "https://github.com/hao-ai-lab/FastVideo";
export const huggingFaceOrg = "https://huggingface.co/FastVideo";
export const showAndTell = `${repo}/discussions/new?category=show-and-tell`;

/** The maintainers in MAINTAINERS.md. Portraits are their GitHub pictures, in components/team/. */
export const maintainers = [
  { name: "William Lin", login: "SolitaryThinker", role: "Maintainer" },
  { name: "Aryan Kumar", login: "aryan5v", role: "Maintainer" },
];

/** Where the community meets. Shown on the home page and in About. */
export const channels = [
  {
    name: "Slack",
    what: "Get help, share results and talk to the team.",
    href: "https://join.slack.com/t/fastvideo/shared_invite/zt-4heayzk81-lOkgpvJRoceuZjNP7pXxJA",
  },
  { name: "Weekly meeting", what: "Join the public developer meeting.", href: `${repo}/discussions/982` },
  { name: "GitHub Discussions", what: "Propose ideas and follow design decisions.", href: `${repo}/discussions` },
  { name: "Hugging Face", what: "Download our open models and datasets.", href: huggingFaceOrg },
  { name: "WeChat", what: "Join the FastVideo WeChat group.", href: `${repo}/discussions/1097` },
  { name: "X", what: "Follow releases and research from Hao AI Lab.", href: "https://x.com/haoailab" },
];

export const contacts = [
  {
    name: "Partnerships",
    what: "Model launches, integrations and sponsorship.",
    action: "Email us",
    href: "mailto:wlsaidhi@gmail.com",
  },
  {
    name: "Bugs and requests",
    what: "Report an issue or request a feature.",
    action: "Open an issue",
    href: `${repo}/issues/new/choose`,
  },
  {
    name: "Security",
    what: "Report a vulnerability privately.",
    action: "Read the policy",
    href: `${repo}/blob/main/SECURITY.md`,
  },
];
