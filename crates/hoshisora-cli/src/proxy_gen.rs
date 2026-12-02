use clap::ValueEnum;

/// Supported reverse proxy and WAF configuration targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ProxyTarget {
    Caddy,
    Nginx,
    Safeline,
}

/// Options controlling generated reverse proxy configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProxyOptions {
    pub target: ProxyTarget,
    pub domain: String,
    pub port: u16,
    pub waf_port: Option<u16>,
    pub base_path: String,
    pub safeline_zone1: bool,
}

/// Normalizes a URL base path: `""` for root (`""` or `"/"`), otherwise `"/<trimmed>"`.
pub fn normalize_base_path(p: &str) -> String {
    let trimmed = p.trim().trim_matches('/');
    if trimmed.is_empty() {
        String::new()
    } else {
        format!("/{trimmed}")
    }
}

/// Generates a ready-to-use reverse proxy or WAF configuration for the given target.
pub fn generate_proxy_config(opts: &ProxyOptions) -> String {
    let base = normalize_base_path(&opts.base_path);
    match opts.target {
        ProxyTarget::Caddy => generate_caddy(opts, &base),
        ProxyTarget::Nginx => generate_nginx(opts, &base),
        ProxyTarget::Safeline => generate_safeline(opts, &base),
    }
}

fn generate_caddy(opts: &ProxyOptions, base: &str) -> String {
    let domain = &opts.domain;
    let port = opts.port;

    let inner = if opts.safeline_zone1 || opts.waf_port.is_some() {
        let waf_port = opts.waf_port.unwrap_or(19008);
        format!(
            "reverse_proxy 127.0.0.1:{waf_port} 127.0.0.1:{port} {{\n\
             \timport waf_proxy_settings\n\
             \thealth_uri {base}/healthz\n\
             \thealth_interval 10s\n\
             \thealth_timeout 2s\n\
             }}"
        )
    } else {
        format!("reverse_proxy 127.0.0.1:{port}")
    };

    let mut body = String::new();
    if opts.safeline_zone1 || opts.waf_port.is_some() {
        body.push_str("\timport cf_origin_tls\n");
    }

    if base.is_empty() {
        for line in inner.lines() {
            body.push('\t');
            body.push_str(line);
            body.push('\n');
        }
    } else {
        body.push_str(&format!("\thandle {base}* {{\n"));
        for line in inner.lines() {
            body.push_str("\t\t");
            body.push_str(line);
            body.push('\n');
        }
        body.push_str("\t}\n");
    }

    format!("{domain} {{\n{body}}}\n")
}

fn generate_nginx(opts: &ProxyOptions, base: &str) -> String {
    let domain = &opts.domain;
    let port = opts.port;
    let subpath_redirect = if base.is_empty() {
        String::new()
    } else {
        format!(
            "\n    # Requires [server].base_path = \"{base}\" in config.toml\n\
             \x20   location = {base} {{\n\
             \x20       return 301 {base}/;\n\
             \x20   }}\n"
        )
    };

    format!(
        "map $http_upgrade $connection_upgrade {{\n\
         \x20   default upgrade;\n\
         \x20   ''      close;\n\
         }}\n\
         \n\
         server {{\n\
         \x20   listen 80;\n\
         \x20   listen [::]:80;\n\
         \x20   server_name {domain};\n\
         {subpath_redirect}\n\
         \x20   location {base}/api/v1/live/ {{\n\
         \x20       proxy_pass http://127.0.0.1:{port};\n\
         \x20       proxy_http_version 1.1;\n\
         \x20       proxy_set_header Upgrade $http_upgrade;\n\
         \x20       proxy_set_header Connection $connection_upgrade;\n\
         \x20       proxy_set_header Host $host;\n\
         \x20       proxy_set_header X-Real-IP $remote_addr;\n\
         \x20       proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;\n\
         \x20       proxy_set_header X-Forwarded-Proto $scheme;\n\
         \x20       proxy_buffering off;\n\
         \x20       proxy_cache off;\n\
         \x20       proxy_read_timeout 3600s;\n\
         \x20       proxy_send_timeout 3600s;\n\
         \x20   }}\n\
         \n\
         \x20   location {base}/assets/ {{\n\
         \x20       proxy_pass http://127.0.0.1:{port};\n\
         \x20       proxy_http_version 1.1;\n\
         \x20       proxy_set_header Host $host;\n\
         \x20       add_header Cache-Control \"public, max-age=31536000, immutable\";\n\
         \x20   }}\n\
         \n\
         \x20   location {base}/ {{\n\
         \x20       proxy_pass http://127.0.0.1:{port};\n\
         \x20       proxy_http_version 1.1;\n\
         \x20       proxy_set_header Host $host;\n\
         \x20       proxy_set_header X-Real-IP $remote_addr;\n\
         \x20       proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;\n\
         \x20       proxy_set_header X-Forwarded-Proto $scheme;\n\
         \x20   }}\n\
         }}\n"
    )
}

fn generate_safeline(opts: &ProxyOptions, base: &str) -> String {
    let domain = &opts.domain;
    let port = opts.port;
    let waf_port = opts.waf_port.unwrap_or(19008);
    let display_base = if base.is_empty() { "/" } else { base };

    format!(
        "# SafeLine WAF Upstream & Rule Checklist for {domain}\n\
         \n\
         [Application]\n\
         domain      = {domain}\n\
         base_path   = {display_base}\n\
         listen_port = {waf_port} (HTTP, behind Caddy Zona 1 TLS termination)\n\
         upstream    = http://127.0.0.1:{port}\n\
         healthcheck = GET {base}/healthz\n\
         \n\
         [Required SafeLine Settings]\n\
         1. WebSocket Pass-Through: ENABLE for {base}/api/v1/live/ws\n\
         2. Response Buffering:     DISABLE on {base}/api/v1/live/sse (EventSource fallback)\n\
         3. Rate-Limit Whitelist:   ALLOW burst map-panning requests on {base}/api/v1/tiles/*\n\
         4. Forwarded Headers:      Preserve Host, X-Real-IP, X-Forwarded-For, X-Forwarded-Proto\n\
         \n\
         [Caddy Zero-502 Fallback]\n\
         reverse_proxy 127.0.0.1:{waf_port} 127.0.0.1:{port} {{\n\
         \timport waf_proxy_settings\n\
         \thealth_uri {base}/healthz\n\
         }}\n"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts(
        target: ProxyTarget,
        base_path: &str,
        waf_port: Option<u16>,
        safeline_zone1: bool,
    ) -> ProxyOptions {
        ProxyOptions {
            target,
            domain: "map.gapin.my.id".to_string(),
            port: 8125,
            waf_port,
            base_path: base_path.to_string(),
            safeline_zone1,
        }
    }

    #[test]
    fn normalizes_base_path_variants() {
        assert_eq!(normalize_base_path(""), "");
        assert_eq!(normalize_base_path("/"), "");
        assert_eq!(normalize_base_path("///"), "");
        assert_eq!(normalize_base_path(" / "), "");
        assert_eq!(normalize_base_path("/map"), "/map");
        assert_eq!(normalize_base_path("/map/"), "/map");
        assert_eq!(normalize_base_path("map"), "/map");
        assert_eq!(normalize_base_path("/mc/map/"), "/mc/map");
    }

    #[test]
    fn caddy_root_standard_and_zone1() {
        let standard = generate_proxy_config(&opts(ProxyTarget::Caddy, "/", None, false));
        assert!(standard.contains("map.gapin.my.id {"));
        assert!(standard.contains("reverse_proxy 127.0.0.1:8125"));
        assert!(!standard.contains("waf_proxy_settings"));
        assert!(!standard.contains("handle "));

        let zone1 = generate_proxy_config(&opts(ProxyTarget::Caddy, "/", Some(19008), true));
        assert!(zone1.contains("import cf_origin_tls"));
        assert!(zone1.contains("reverse_proxy 127.0.0.1:19008 127.0.0.1:8125 {"));
        assert!(zone1.contains("import waf_proxy_settings"));
        assert!(zone1.contains("health_uri /healthz"));
        assert!(!zone1.contains("handle "));

        let waf_only = generate_proxy_config(&opts(ProxyTarget::Caddy, "", Some(19010), false));
        assert!(waf_only.contains("reverse_proxy 127.0.0.1:19010 127.0.0.1:8125 {"));
    }

    #[test]
    fn caddy_subpath_standard_and_zone1() {
        let standard = generate_proxy_config(&opts(ProxyTarget::Caddy, "/map/", None, false));
        assert!(standard.contains("handle /map* {"));
        assert!(standard.contains("reverse_proxy 127.0.0.1:8125"));

        let zone1 = generate_proxy_config(&opts(ProxyTarget::Caddy, "/map", None, true));
        assert!(zone1.contains("import cf_origin_tls"));
        assert!(zone1.contains("handle /map* {"));
        assert!(zone1.contains("reverse_proxy 127.0.0.1:19008 127.0.0.1:8125 {"));
        assert!(zone1.contains("import waf_proxy_settings"));
        assert!(zone1.contains("health_uri /map/healthz"));
    }

    #[test]
    fn nginx_root_and_subpath() {
        let root = generate_proxy_config(&opts(ProxyTarget::Nginx, "/", None, false));
        assert!(root.contains("map $http_upgrade $connection_upgrade"));
        assert!(root.contains("server_name map.gapin.my.id;"));
        assert!(root.contains("location /api/v1/live/ {"));
        assert!(root.contains("proxy_http_version 1.1;"));
        assert!(root.contains("proxy_buffering off;"));
        assert!(root.contains("proxy_read_timeout 3600s;"));
        assert!(root.contains("location /assets/ {"));
        assert!(root.contains("Cache-Control \"public, max-age=31536000, immutable\""));
        assert!(root.contains("location / {"));
        assert!(!root.contains("location = /"));

        let sub = generate_proxy_config(&opts(ProxyTarget::Nginx, "/map/", None, false));
        assert!(sub.contains("location = /map {"));
        assert!(sub.contains("location /map/api/v1/live/ {"));
        assert!(sub.contains("location /map/assets/ {"));
        assert!(sub.contains("location /map/ {"));
        assert!(sub.contains("proxy_buffering off;"));
    }

    #[test]
    fn safeline_root_and_subpath() {
        let root = generate_proxy_config(&opts(ProxyTarget::Safeline, "/", Some(19008), true));
        assert!(root.contains("upstream    = http://127.0.0.1:8125"));
        assert!(root.contains("listen_port = 19008"));
        assert!(root.contains("/api/v1/live/ws"));
        assert!(root.contains("/api/v1/live/sse"));
        assert!(root.contains("/api/v1/tiles/*"));
        assert!(root.contains("reverse_proxy 127.0.0.1:19008 127.0.0.1:8125 {"));

        let sub = generate_proxy_config(&opts(ProxyTarget::Safeline, "/map", Some(19009), true));
        assert!(sub.contains("base_path   = /map"));
        assert!(sub.contains("listen_port = 19009"));
        assert!(sub.contains("/map/api/v1/live/ws"));
        assert!(sub.contains("/map/api/v1/live/sse"));
        assert!(sub.contains("/map/api/v1/tiles/*"));
        assert!(sub.contains("health_uri /map/healthz"));
    }
}
